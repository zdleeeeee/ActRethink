"""Stateless local multi-image/text judge. Never uses stage3 action decoding."""
import argparse
import base64
import io
from pathlib import Path
import threading


def merge_eos_token_ids(model_eos, tokenizer_eos):
    """Keep model stops and also accept the tokenizer's chat end token."""
    ids = set()
    for value in (model_eos, tokenizer_eos):
        if value is None:
            continue
        ids.update([value] if isinstance(value, int) else value)
    if not ids:
        raise ValueError('judge has no configured EOS token')
    return sorted(ids)


class Backend:
    def __init__(self, path):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.torch = torch
        self.path = str(Path(path).resolve())
        self.processor = AutoProcessor.from_pretrained(self.path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.path, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
            attn_implementation='sdpa', local_files_only=True).eval()

    def generate(self, messages, max_tokens=2048, temperature=.5):
        from PIL import Image
        images = []
        for message in messages:
            if isinstance(message.get('content'), list):
                for item in message['content']:
                    if item.get('type') == 'image_url':
                        url = item['image_url']
                        if isinstance(url, dict):
                            url = url['url']
                        if not url.startswith('data:image/') or ';base64,' not in url:
                            raise ValueError('judge accepts inline images only')
                        images.append(Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))).convert('RGB'))
        text = self.processor.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text], images=images or None, return_tensors='pt').to('cuda:0')
        length = inputs.input_ids.shape[1]
        if length + max_tokens > 131072:
            raise ValueError('judge context budget exceeded')
        eos = merge_eos_token_ids(self.model.generation_config.eos_token_id,
                                  self.processor.tokenizer.eos_token_id)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True,
                temperature=temperature, top_p=.95, logits_to_keep=1, use_cache=True,
                eos_token_id=eos)
        tokens = output[0, length:]
        reason = 'stop' if len(tokens) and tokens[-1].item() in eos else 'length'
        answer = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        return {'choices': [{'index': 0, 'finish_reason': reason,
                             'message': {'role': 'assistant', 'content': answer}}],
                'model': self.path, 'usage': {'prompt_tokens': length, 'completion_tokens': len(tokens)}}


def create_app(backend):
    from fastapi import FastAPI, HTTPException
    app = FastAPI()
    lock = threading.Lock()

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_path': backend.path, 'role': 'exploratory_local_judge',
                'backend': 'transformers_bf16_sdpa', 'history': 'stateless'}

    @app.post('/v1/chat/completions')
    def complete(body: dict):
        if body.get('stream'):
            raise HTTPException(400, 'streaming is unsupported')
        with lock:
            try:
                return backend.generate(body['messages'], int(body.get('max_tokens', 2048)),
                                        float(body.get('temperature', .5)))
            except Exception as exc:
                raise HTTPException(500, str(exc)) from exc
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--port', type=int, default=18003)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(Backend(args.model_path)), host='127.0.0.1', port=args.port)

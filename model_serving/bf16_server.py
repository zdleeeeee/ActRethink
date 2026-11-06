"""Single-session HF/BF16 compatibility service; intentionally no FP8/MTP cache."""
import argparse
import base64
import copy
import io
import json
from pathlib import Path
import sys
import threading
import time

SOURCE = Path(__file__).resolve().parents[1] / 'qwen3.5-weihao-history_reasoning_1004'
sys.path.insert(0, str(SOURCE))
from reasoning_sliding import ReasoningSlidingHistory


class Session:
    def __init__(self, force_thinking_steps=135, history_rounds=15):
        self.interval = force_thinking_steps
        self.history_rounds = history_rounds
        self.reset()

    def reset(self):
        self.system = None
        self.steps_since_thinking = 0
        self.total_turns = 0
        self.history = ReasoningSlidingHistory(self.history_rounds,
                                              self.interval if self.interval > 0 else None)

    def prepare(self, system, user):
        if self.system is not None and self.system != system:
            self.reset()
        self.system = system
        return [{'role':'system','content':system}] + copy.deepcopy(self.history.messages) + [copy.deepcopy(user)]

    def force_thinking(self):
        return self.interval > 0 and self.steps_since_thinking >= self.interval - 1

    def commit(self, user, reply):
        self.history.append_turn(user, reply)
        self.steps_since_thinking = 0 if reply.startswith('<|thought_start|>') else self.steps_since_thinking + 1
        self.total_turns += 1


def generation_text(processor, messages):
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) + '<|im_start|>assistant\n'


class ContextLimit(Exception):
    pass


class HFBackend:
    def __init__(self, model_path, max_len=131072):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.torch = torch
        self.model_path = str(Path(model_path).resolve())
        self.max_len = max_len
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.model_path, dtype=torch.bfloat16, device_map={'':'cuda:0'},
            attn_implementation='sdpa', local_files_only=True).eval()
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

    def generate(self, messages, max_tokens, force_thinking):
        from PIL import Image
        from transformers import LogitsProcessor, LogitsProcessorList
        torch = self.torch
        images = []
        for message in messages:
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for item in content:
                if item.get('type') == 'image_url':
                    url = item['image_url']
                    url = url['url'] if isinstance(url,dict) else url
                    if not url.startswith('data:image/') or ';base64,' not in url:
                        raise ValueError('only inline base64 images are supported')
                    images.append(Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1]))).convert('RGB'))
        text = generation_text(self.processor, messages)
        inputs = self.processor(text=[text], images=images or None, return_tensors='pt')
        prompt_len = inputs.input_ids.shape[1]
        if prompt_len + max_tokens > self.max_len:
            raise ContextLimit(f'{prompt_len}+{max_tokens} exceeds {self.max_len}')
        inputs = inputs.to('cuda:0')
        tokenizer = self.processor.tokenizer
        thought_start = tokenizer.convert_tokens_to_ids('<|thought_start|>')
        thought_end = tokenizer.convert_tokens_to_ids('<|thought_end|>')
        action_start = tokenizer.convert_tokens_to_ids('<|action_start|>')
        action_end = tokenizer.convert_tokens_to_ids('<|action_end|>')

        class PhaseSampling(LogitsProcessor):
            def __call__(self, ids, scores):
                generated = ids[0,prompt_len:].tolist()
                if not generated and force_thinking:
                    scores.fill_(-float('inf')); scores[:,thought_start] = 0
                    return scores
                phase = False
                for token in generated:
                    if token == thought_start: phase = True
                    elif token in (thought_end,action_start,action_end): phase = False
                scores = scores / (.6 if phase else 1.)
                if phase:
                    ordered, indices = scores.sort(descending=True)
                    probabilities = ordered.softmax(-1)
                    remove = probabilities.cumsum(-1) - probabilities >= .95
                    scores = scores.scatter(1,indices,ordered.masked_fill(remove,-float('inf')))
                return scores

        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=True, temperature=1., top_p=1., top_k=0,
                logits_processor=LogitsProcessorList([PhaseSampling()]),
                eos_token_id=list(set([tokenizer.eos_token_id,
                                      tokenizer.convert_tokens_to_ids('<|im_end|>'), action_end])),
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                use_cache=True, logits_to_keep=1)
        tokens = output[0,prompt_len:]
        reply = tokenizer.decode(tokens,skip_special_tokens=False).removesuffix('<|im_end|>')
        self.last_prompt_tokens = prompt_len
        self.last_completion_tokens = len(tokens)
        return reply


def create_app(backend, *, force_thinking_steps=135, history_rounds=15,
               max_context_images=135, idle_reset_secs=3600, log_file=None):
    import importlib.metadata
    from fastapi import FastAPI, HTTPException
    app = FastAPI()
    session = Session(force_thinking_steps,history_rounds)
    lock = threading.Lock()
    last_finished = time.monotonic()
    def emit(event):
        event['time'] = time.time()
        if log_file:
            with Path(log_file).open('a',encoding='utf-8') as log:
                log.write(json.dumps(event,ensure_ascii=False)+'\n')

    @app.get('/health')
    def health():
        with lock:
            return {'status':'ok','backend':'transformers_bf16_sdpa','dtype':'bfloat16',
                    'model_path':backend.model_path, 'context_scheme':'reasoning_reprefill',
                    'max_len':backend.max_len,'max_context_images':max_context_images,
                    'force_thinking_steps':force_thinking_steps,'reasoning_history_rounds':history_rounds,
                    'cycle_images':None,'total_turns':session.total_turns,
                    'steps_since_thinking':session.steps_since_thinking,
                    'reasoning_rounds':len(session.history.reasoning),
                    'continuous_frames':len(session.history.continuous)//2,
                    'reasoning_temperature':.6,'reasoning_top_p':.95,'action_temperature':1.,'action_top_p':1.,
                    'cache_implementation':'HF generate per-request cache; no cross-request KV reuse',
                    'differences':['BF16 weights and activations, no FP8 quantization',
                                   'SDPA attention; no custom CUDA graphs or MTP speculative decoding',
                                   'standard HF image preprocessing and sampling',
                                   'full retained-context prefill on every request'],
                    'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers']}}

    @app.post('/reset')
    def reset():
        nonlocal last_finished
        with lock:
            session.reset(); last_finished = time.monotonic(); emit({'event':'reset'})
            return {'status':'ok'}

    @app.post('/v1/chat/completions')
    def complete(payload:dict):
        nonlocal last_finished
        if payload.get('stream'):
            raise HTTPException(400,'BF16 compatibility endpoint supports stream=false only')
        messages = payload.get('messages',[])
        if not messages or messages[-1].get('role') != 'user':
            raise HTTPException(400,'last message must be user')
        system = messages[0].get('content','') if messages[0].get('role') == 'system' else ''
        user = messages[-1]
        max_tokens = payload.get('max_tokens',2048)
        if not isinstance(max_tokens,int) or not 1 <= max_tokens <= 4096:
            raise HTTPException(400,'max_tokens must be 1..4096')
        with lock:
            if time.monotonic()-last_finished > idle_reset_secs:
                session.reset(); emit({'event':'reset','reason':'idle'})
            if session.system is not None and session.system != system:
                emit({'event':'reset','reason':'system_prompt_changed'})
            context = session.prepare(system,user)
            while len(context)//2 > max_context_images:
                if session.history.continuous: session.history.clear_continuous()
                elif session.history.reasoning: session.history.reasoning.pop(0)
                else: break
                context = session.prepare(system,user)
            force = session.force_thinking()
            started = time.monotonic()
            while True:
                try:
                    reply = backend.generate(context,max_tokens,force)
                    break
                except ContextLimit:
                    if session.history.continuous: session.history.clear_continuous()
                    elif session.history.reasoning: session.history.reasoning.pop(0)
                    else: raise HTTPException(400,'current frame exceeds context budget')
                    emit({'event':'compact','reason':'token_budget'})
                    context = session.prepare(system,user)
                except Exception as exc:
                    emit({'event':'generation_error','error':str(exc)})
                    raise HTTPException(500,str(exc)) from exc
            session.commit(user,reply)
            last_finished = time.monotonic()
            emit({'event':'generation','turn':session.total_turns,'force_thinking':force,
                  'seconds':last_finished-started,'prompt_tokens':backend.last_prompt_tokens,
                  'completion_tokens':backend.last_completion_tokens,'reply':reply})
            return {'id':f'bf16-{time.time_ns()}','object':'chat.completion','created':int(time.time()),
                    'model':Path(backend.model_path).name,
                    'choices':[{'index':0,'message':{'role':'assistant','content':reply},
                                'finish_reason':'stop' if '<|action_end|>' in reply else 'length'}],
                    'usage':{'prompt_tokens':backend.last_prompt_tokens,
                             'completion_tokens':backend.last_completion_tokens,
                             'total_tokens':backend.last_prompt_tokens+backend.last_completion_tokens}}
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',required=True)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8002)
    parser.add_argument('--max-len',type=int,default=131072)
    parser.add_argument('--force-thinking-steps',type=int,default=135)
    parser.add_argument('--reasoning-history-rounds',type=int,default=15)
    parser.add_argument('--max-context-images',type=int,default=135)
    parser.add_argument('--log-file',type=Path)
    args = parser.parse_args()
    if args.log_file: args.log_file.parent.mkdir(parents=True,exist_ok=True)
    backend = HFBackend(args.model_path,args.max_len)
    app = create_app(backend,force_thinking_steps=args.force_thinking_steps,
                     history_rounds=args.reasoning_history_rounds,max_context_images=args.max_context_images,
                     log_file=args.log_file)
    import uvicorn
    uvicorn.run(app,host=args.host,port=args.port)

if __name__=='__main__': main()

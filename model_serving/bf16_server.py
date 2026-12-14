"""Single-session HF/BF16 service with guarded cross-request prefix reuse."""
import argparse
import copy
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
    # Newer processors normalize image_url parts in place. Keep the HTTP/history
    # representation intact so repeated preparation still sees every image.
    return processor.apply_chat_template(copy.deepcopy(messages), tokenize=False, add_generation_prompt=False) + '<|im_start|>assistant\n'


class ContextLimit(Exception):
    pass


class HFBackend:
    def __init__(self, model_path, max_len=131072, cache_mode='prefix'):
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
        self.cache_mode = cache_mode
        if __package__:
            from .bf16_prefix import PrefixCache
        else:
            from bf16_prefix import PrefixCache
        self.prefix = PrefixCache()
        if __package__:
            from .bf16_inputs import IncrementalInputs
        else:
            from bf16_inputs import IncrementalInputs
        self.incremental_inputs = IncrementalInputs(self.processor)
        self.last_timings = {}

    def reset_cache(self):
        self.prefix.clear()
        if hasattr(self, 'incremental_inputs'):
            self.incremental_inputs.clear()
        self.model.model.rope_deltas = None

    def generate(self, messages, max_tokens, force_thinking):
        try:
            return self._generate(messages, max_tokens, force_thinking)
        except BaseException:
            self.reset_cache()
            raise

    def _generate(self, messages, max_tokens, force_thinking):
        from transformers import LogitsProcessorList
        if __package__:
            from .bf16_inputs import PhaseSampling
        else:
            from bf16_inputs import PhaseSampling
        torch = self.torch
        started = time.perf_counter()
        urls = []
        for message in messages:
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for item in content:
                if item.get('type') == 'image_url':
                    url = item['image_url']
                    url = url['url'] if isinstance(url,dict) else url
                    urls.append(url)
        text = generation_text(self.processor, messages)
        rebuilt = False
        if self.cache_mode == 'prefix':
            inputs = self.incremental_inputs.prepare(text, urls)
        else:
            # Keep the official full processor as the rollback/reference path.
            from PIL import Image
            import base64
            import io
            images = []
            for url in urls:
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('only inline base64 images are supported')
                with Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))) as image:
                    images.append(image.convert('RGB'))
            inputs = self.processor(text=[text], images=images or None, return_tensors='pt')
        prompt_len = inputs['input_ids'].shape[1]
        if prompt_len + max_tokens > self.max_len:
            raise ContextLimit(f'{prompt_len}+{max_tokens} exceeds {self.max_len}')
        device = self.model.device
        cached = 0
        positions = None
        if self.cache_mode == 'prefix':
            if __package__:
                from .bf16_prefix import full_positions
            else:
                from bf16_prefix import full_positions
            positions, deltas = full_positions(self.model, inputs)
            image_keys = self.incremental_inputs.keys
            cached = self.prefix.match(inputs['input_ids'], positions, image_keys)
            if cached and self.incremental_inputs.reused_images != len(self.prefix.images):
                cached = 0
            if cached:
                inputs = dict(inputs)
                grids = inputs.get('image_grid_thw')
                if grids is not None:
                    grids = grids[len(self.prefix.images):]
                    if len(grids):
                        inputs['image_grid_thw'] = grids
                    else:
                        inputs.pop('image_grid_thw')
                inputs['past_key_values'] = self.prefix.kv
            else:
                self.prefix.clear()
                if self.incremental_inputs.reused_images:
                    # Images were skipped optimistically using metadata; a token
                    # or position mismatch invalidates their KV, so replay all.
                    inputs = self.incremental_inputs.prepare(text, urls, force_full=True)
                    positions, deltas = full_positions(self.model, inputs)
                    rebuilt = True
            inputs['position_ids'] = positions
            self.model.model.rope_deltas = deltas.to(device)
        inputs = {key: value.to(device) if hasattr(value, 'to') else value for key, value in inputs.items()}
        if device.type == 'cuda': torch.cuda.synchronize(device)
        preprocessed = time.perf_counter()
        tokenizer = self.processor.tokenizer
        action_end = tokenizer.convert_tokens_to_ids('<|action_end|>')

        # GPU events split vision/LM prefill from autoregressive decoding.
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if device.type == 'cuda' else None
        first = [True]
        def before(module, args):
            if first[0] and events: events[0].record()
        def after(module, args, output):
            if first[0]:
                if events: events[1].record()
                first[0] = False
        hooks = [self.model.register_forward_pre_hook(before), self.model.register_forward_hook(after)]
        try:
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=max_tokens, do_sample=True, temperature=1., top_p=1., top_k=0,
                    logits_processor=LogitsProcessorList([PhaseSampling(tokenizer, prompt_len, force_thinking)]),
                    eos_token_id=list(set([tokenizer.eos_token_id,
                                          tokenizer.convert_tokens_to_ids('<|im_end|>'), action_end])),
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    use_cache=True, logits_to_keep=1, return_dict_in_generate=True)
            if events:
                events[2].record(); torch.cuda.synchronize(device)
        except BaseException:
            self.reset_cache()
            raise
        finally:
            for hook in hooks: hook.remove()
        finished = time.perf_counter()
        sequences = output.sequences
        tokens = sequences[0,prompt_len:]
        if self.cache_mode == 'prefix':
            kv = output.past_key_values
            count = kv.get_seq_length()
            generated_count = max(0, count - prompt_len)
            extra = positions[..., -1:] + torch.arange(1, generated_count + 1).view(1, 1, -1)
            all_positions = torch.cat([positions, extra], dim=-1)
            self.prefix.commit(kv, sequences[:, :count], all_positions[..., :count], image_keys)
        reply = tokenizer.decode(tokens,skip_special_tokens=False).removesuffix('<|im_end|>')
        self.last_prompt_tokens = prompt_len
        self.last_completion_tokens = len(tokens)
        self.last_timings = {'preprocess_ms': (preprocessed-started)*1000,
            'generate_ms': (finished-preprocessed)*1000, 'cached_tokens': cached,
            'prefill_tokens': prompt_len-cached,
            'processed_images': self.incremental_inputs.processed_images if self.cache_mode == 'prefix' else len(urls),
            'input_rebuilt': rebuilt,
            'prefill_images': int(inputs['image_grid_thw'].shape[0]) if inputs.get('image_grid_thw') is not None else 0}
        if events:
            self.last_timings.update(prefill_ms=events[0].elapsed_time(events[1]),
                                     decode_ms=events[1].elapsed_time(events[2]))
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

    def reset_backend():
        if hasattr(backend, 'reset_cache'):
            backend.reset_cache()

    @app.get('/health')
    def health():
        with lock:
            return {'status':'ok','backend':'transformers_bf16_sdpa','dtype':'bfloat16',
                    'model_path':backend.model_path, 'context_scheme':'reasoning_reprefill',
                    'training_context_export':True,
                    'max_len':backend.max_len,'max_context_images':max_context_images,
                    'force_thinking_steps':force_thinking_steps,'reasoning_history_rounds':history_rounds,
                    'cycle_images':None,'total_turns':session.total_turns,
                    'steps_since_thinking':session.steps_since_thinking,
                    'reasoning_rounds':len(session.history.reasoning),
                    'continuous_frames':len(session.history.continuous)//2,
                    'reasoning_temperature':.6,'reasoning_top_p':.95,'action_temperature':1.,'action_top_p':1.,
                    'cache_mode':getattr(backend,'cache_mode','off'),
                    'input_preparation':('new_images_only_with_grid_metadata'
                        if getattr(backend,'cache_mode','off')=='prefix' and hasattr(backend,'incremental_inputs')
                        else 'full_processor'),
                    'cache_implementation':('HF hybrid state, exact token/position/image prefix reuse'
                                            if getattr(backend,'cache_mode','off')=='prefix' else
                                            'HF generate per-request cache; full retained-context prefill'),
                    'last_timings':getattr(backend,'last_timings',{}),
                    'differences':['BF16 weights and activations, no FP8 quantization',
                                   'SDPA attention; no custom CUDA graphs or MTP speculative decoding',
                                   'standard HF image preprocessing and sampling',
                                   ('exact-prefix reuse; rebuild after history compaction or prompt changes'
                                    if getattr(backend,'cache_mode','off')=='prefix' else
                                    'full retained-context prefill on every request')],
                    'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers']}}

    @app.post('/reset')
    def reset():
        nonlocal last_finished
        with lock:
            session.reset(); reset_backend(); last_finished = time.monotonic(); emit({'event':'reset'})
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
                session.reset(); reset_backend(); emit({'event':'reset','reason':'idle'})
            if session.system is not None and session.system != system:
                reset_backend()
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
                    reset_backend()
                    if session.history.continuous: session.history.clear_continuous()
                    elif session.history.reasoning: session.history.reasoning.pop(0)
                    else: raise HTTPException(400,'current frame exceeds context budget')
                    emit({'event':'compact','reason':'token_budget'})
                    context = session.prepare(system,user)
                except Exception as exc:
                    reset_backend()
                    emit({'event':'generation_error','error':str(exc)})
                    raise HTTPException(500,str(exc)) from exc
            training_context = None
            if payload.get('include_training_context'):
                training_context = {'schema':1, 'messages':copy.deepcopy(context),
                                    'chat_template_kwargs':{'enable_thinking':False}}
            session.commit(user,reply)
            last_finished = time.monotonic()
            emit({'event':'generation','turn':session.total_turns,'force_thinking':force,
                  'seconds':last_finished-started,'prompt_tokens':backend.last_prompt_tokens,
                  'completion_tokens':backend.last_completion_tokens,
                  'timing':getattr(backend,'last_timings',{}),'reply':reply})
            response = {'id':f'bf16-{time.time_ns()}','object':'chat.completion','created':int(time.time()),
                    'model':Path(backend.model_path).name,
                    'choices':[{'index':0,'message':{'role':'assistant','content':reply},
                                'finish_reason':'stop' if '<|action_end|>' in reply else 'length'}],
                    'usage':{'prompt_tokens':backend.last_prompt_tokens,
                             'completion_tokens':backend.last_completion_tokens,
                             'total_tokens':backend.last_prompt_tokens+backend.last_completion_tokens}}
            if training_context is not None:
                response['training_context'] = training_context
            return response
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',required=True)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8002)
    parser.add_argument('--max-len',type=int,default=131072)
    parser.add_argument('--cache-mode',choices=['prefix','off'],default='prefix')
    parser.add_argument('--force-thinking-steps',type=int,default=135)
    parser.add_argument('--reasoning-history-rounds',type=int,default=15)
    parser.add_argument('--max-context-images',type=int,default=135)
    parser.add_argument('--log-file',type=Path)
    args = parser.parse_args()
    if args.log_file: args.log_file.parent.mkdir(parents=True,exist_ok=True)
    backend = HFBackend(args.model_path,args.max_len,args.cache_mode)
    app = create_app(backend,force_thinking_steps=args.force_thinking_steps,
                     history_rounds=args.reasoning_history_rounds,max_context_images=args.max_context_images,
                     log_file=args.log_file)
    import uvicorn
    uvicorn.run(app,host=args.host,port=args.port)

if __name__=='__main__': main()

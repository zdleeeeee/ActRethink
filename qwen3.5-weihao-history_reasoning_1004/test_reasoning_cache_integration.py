"""Numeric integration of sparse server bookkeeping and actual cache compaction."""
import unittest
from unittest.mock import patch


class ReasoningCacheIntegrationTests(unittest.TestCase):
    @patch.dict("os.environ", {"FUSED_SLIDING": "0"})
    def test_twenty_reasoning_rounds_match_compacted_absolute_positions(self):
        import ast, copy, os
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        from reasoning_sliding import ReasoningSlidingHistory
        ns=dict(copy=copy,os=os,torch=torch,DEVICE='cpu',DTYPE=torch.float64,ROT_DIMS=4,RUNTIME_THETA=10000.,ReasoningSlidingHistory=ReasoningSlidingHistory,Req=lambda:SimpleNamespace(pos=0,rope_pos=0))
        tree=ast.parse(Path(__file__).with_name('server.py').read_text())
        for name in ('SessionState','_slide_reasoning_turns','_record_history','_advance_context_window'):
            node=next(n for n in tree.body if getattr(n,'name',None)==name)
            exec(compile(ast.Module(body=[node],type_ignores=[]),'server.py','exec'),ns)
        cls=next(n for n in ast.parse(Path(__file__).with_name('infer.py').read_text()).body if getattr(n,'name',None)=='GraphExecutor')
        methods=[n for n in cls.body if getattr(n,'name',None) in ('_apply_rope_shift','_spinback_factors','_spin_back','evict_mtp_span','evict_turn_span')]
        module=ast.Module(body=[ast.ClassDef(name='Executor',bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[])
        exec(compile(ast.fix_missing_locations(module),'infer.py','exec'),ns)
        st=ns['SessionState'](); ex=ns['Executor']()
        ns.update(_state=st,_executor=ex,_context_scheme='reasoning_sliding',_reasoning_history_rounds=15,_force_thinking_steps=120,_emit=lambda e:None)
        st.system_prefix=2; st.system_prompt='system'; st.context_initialized=True; st.req.pos=st.req.rope_pos=2
        ex.kv_seq=torch.tensor(2); ex.mtp_seq=torch.tensor(0)
        ex.kv={'layer':(torch.zeros(1,1024,1,4,dtype=torch.float64),torch.zeros(1,1024,1,4,dtype=torch.float64))}
        ex.mtp_kc=torch.zeros(1,1024,1,4,dtype=torch.float64); ex.mtp_vc=ex.mtp_kc.clone()
        base=torch.tensor([1.,2.,3.,4.],dtype=torch.float64); freq=torch.tensor([1.,.01,1.,.01],dtype=torch.float64); rotated=torch.tensor([-3.,-4.,1.,2.],dtype=torch.float64)
        def key(p):
            return base*(p*freq).cos()+rotated*(p*freq).sin()
        turns={}; history=[]; ordinary=[]

        def write_turn(frame, count, span, draft):
            pos=st.req.pos; rope=st.req.rope_pos; mtp=int(ex.mtp_seq)
            for row in range(count):
                ex.kv['layer'][0][0,pos+row,0]=key(rope+min(row,span-1))
                ex.kv['layer'][1][0,pos+row,0]=frame
            for row in range(draft):
                ex.mtp_kc[0,mtp+row,0]=key(rope+row); ex.mtp_vc[0,mtp+row,0]=frame
            st.req.pos+=count; st.req.rope_pos+=span; ex.kv_seq+=count; ex.mtp_seq+=draft
            st.turn_kv_counts.append(count); st.turn_rope_counts.append(span); st.turn_mtp_counts.append(draft)
            turns[frame]=(count,span,draft)

        for frame in range(1,59):
            if st.reasoning_replay:
                # Fresh prefill at the compacted prefix position, including
                # the complete assistant envelope, has no historical MTP seed.
                latest=history[-1]
                count,span,_=turns[latest]
                write_turn(latest,count+2,span+2,0)
                st.reasoning_replay=False
            count=7+frame%4; span=3+frame%2; draft=frame%3
            write_turn(frame,count,span,draft)
            st.pending_close=True; st.pending_tail=frame
            new=(frame-1)%3==0
            reply=('<|thought_start|>plan '+str(frame)+'<|thought_end|>' if new else '')+'<|action_start|>W<|action_end|>'
            ns['_record_history']({'role':'user','content':[{'type':'image_url','image_url':{'url':str(frame)}}]},reply)
            assert not ns['_advance_context_window']()
            if new: history=(history+[frame])[-15:]; ordinary=[]
            else: ordinary.append(frame)
            pos=rope=2; mtp=0
            cached_history=history[:-1] if st.reasoning_replay else history
            for retained in cached_history+ordinary:
                count,span,draft=turns[retained]
                for row in range(count):
                    torch.testing.assert_close(ex.kv['layer'][0][0,pos+row,0],key(rope+min(row,span-1)),rtol=1e-6,atol=1e-6)
                    assert (ex.kv['layer'][1][0,pos+row,0]==retained).all()
                for row in range(draft):
                    torch.testing.assert_close(ex.mtp_kc[0,mtp+row,0],key(rope+row),rtol=1e-6,atol=1e-6)
                    assert (ex.mtp_vc[0,mtp+row,0]==retained).all()
                pos+=count; rope+=span; mtp+=draft
            assert (st.req.pos,st.req.rope_pos,int(ex.mtp_seq))==(pos,rope,mtp)
            assert st.reasoning_replay == new
            if new:
                assert not st.pending_close and st.pending_tail is None
            else:
                assert st.pending_close and st.pending_tail==frame
            assert (ex.kv['layer'][0][0,:2] == 0).all(), 'system keys must not rotate'
        assert history==list(range(16,59,3))


if __name__ == "__main__":
    unittest.main()

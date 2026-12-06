"""Explicit synthetic external-service fixtures for runnable evaluation CLIs."""
import tempfile,hashlib,json
from .encoders import mock_encoder
from .consistency import ConsistentStore
from .engine import Engine
from .smoke import stream
from .provenance import source_identity

def factory():
    owner=tempfile.TemporaryDirectory(prefix='steer_mock_eval_')
    encoder=mock_encoder(16);engine=Engine(encoder,ConsistentStore(owner.name),rule_only=True)
    engine._fixture_temporary_owner=owner
    memories=stream(encoder)
    metadata={'service_kind':'synthetic_offline','dataset':'authored_control_not_PersonaMem_or_LOCOMO',
        'judge_model':'synthetic_substring_contract','generation_model':'retrieved_context_echo','base_encoder':encoder.spec,
        'data_sha256':hashlib.sha256(json.dumps([m.dict() for m in memories],sort_keys=True).encode()).hexdigest(),
        'prompt_sha256':hashlib.sha256(b'mock context echo').hexdigest(),'seed':17,'api_calls':0,'api_cost':0,**source_identity()}
    def generate(question,context):return context
    def judge(question,prediction,target):return float(target in prediction.lower())
    questions=[{'question_id':'control_q','conversation_id':'control','question_type':'contract','question':'tea','target':'tea','user_id':'alice'}]
    return engine,memories,questions,generate,judge,metadata

"""Reconstructed query extraction contract; never infer entities from QA gold.

Upstream ships a blank search prompt and assumes a function-call response.
Require its original tool explicitly, without changing its schema or prompt.
Ordinary answers and malformed calls fail closed before upstream can swallow
the parsing exception. This changes evaluation protocol, not learned states.
"""
import hashlib
from .paid_api import LLM,canonical,parse_json

REVISION='retrieval_required_tool_v2'
FUNCTION='extract_search_entities'

def revision_manifest(base_config_hash):
    from l1_memory.graphs.tools import SEARCH_ENTITY_EXTRACTION_TOOL
    from l1_memory.graphs.utils import SEARCH_ENTITY_EXTRACTION_PROMPT
    return {'revision':REVISION,'base_config_hash':base_config_hash,
        'tool_choice':{'type':'function','function':{'name':FUNCTION}},
        'original_prompt_sha256':hashlib.sha256(SEARCH_ENTITY_EXTRACTION_PROMPT.encode()).hexdigest(),
        'original_tool_sha256':hashlib.sha256(canonical(SEARCH_ENTITY_EXTRACTION_TOOL).encode()).hexdigest(),
        'choice':'Reconstruction repair of upstream blank-prompt/auto-tool contract; same for every arm',
        'validation':'Exactly one named call, entities array of nonempty strings; explicit empty array allowed; otherwise fail before retrieval',
        'retry':'Existing identical-request bounded retry, maximum two extra calls via shared USD50 ledger',
        'legacy_results':'Original predictions.jsonl preserved; never mix evaluation revisions'}

def parse_search_response(body):
    message=body['choices'][0]['message'];calls=message.get('tool_calls')
    if not isinstance(calls,list) or len(calls)!=1:
        raise TypeError('Retrieval requires exactly one actual extract_search_entities tool call')
    function=calls[0]['function']
    if function['name']!=FUNCTION:raise TypeError('Wrong retrieval tool name')
    arguments=parse_json(function['arguments'])
    if not isinstance(arguments,dict) or set(arguments)!={'entities'}:
        raise TypeError('Retrieval arguments must contain only entities')
    entities=arguments['entities']
    if not isinstance(entities,list) or any(not isinstance(x,str) or not x.strip() for x in entities):
        raise TypeError('Retrieval entities must be an array of nonempty strings')
    return {'content':message.get('content'),'tool_calls':[{'name':FUNCTION,'arguments':arguments}]}

class RequiredRetrievalLLM(LLM):
    def generate_response(self,messages,tools=None,tool_choice=None,**kwargs):
        if not tools or len(tools)!=1 or tools[0]['function']['name']!=FUNCTION:
            raise TypeError('RequiredRetrievalLLM accepts only the original search tool')
        forced={'type':'function','function':{'name':FUNCTION}}
        if tool_choice is not None and tool_choice!=forced:raise TypeError('Conflicting retrieval tool choice')
        return self.parsed_call(messages,parse_search_response,tools=tools,tool_choice=forced,max_tokens=4096)

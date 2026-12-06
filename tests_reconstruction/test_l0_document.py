"""Schema/lineage unit tests, not benchmark embedding or accuracy evidence."""
import unittest,torch
from steer_mem.operations import Memory
from steer_mem.l0_document import build_l0_document

class L0DocumentTests(unittest.TestCase):
    def memory(self,conclusions):
        return Memory('m','isolated-user','Observed fact',[1.,0.,0.],'A','r','v','2026-01-01T00:00:00+00:00','2026-01-01T00:00:00+00:00',source_document={'conclusions':conclusions})
    def test_scoped_conclusion_survives_in_original_native_atomic_unit_schema(self):
        encoded=[]
        def encode(text):encoded.append(text);return torch.tensor([0.,1.,0.])
        doc=build_l0_document(self.memory([{'content':'Supported conclusion','tag':'preference'}]),encode)
        self.assertEqual(encoded,['Supported conclusion']);self.assertEqual(len(doc['atomic_units']),2)
        self.assertEqual(doc['atomic_units'][1]['unit_id'],'m_conclusion_0');self.assertEqual(doc['atomic_units'][1]['unit_type'],'conclusion')
        self.assertEqual(doc['metadata']['user_id'],'isolated-user');self.assertEqual(doc['atomic_units'][0]['content'],'Observed fact')
    def test_bad_conclusion_schema_or_embedding_cannot_silently_disappear(self):
        with self.assertRaises(ValueError):build_l0_document(self.memory(['malformed']),lambda _:None)
        with self.assertRaises(ValueError):build_l0_document(self.memory([{'content':'x'}]),lambda _:torch.zeros(3))

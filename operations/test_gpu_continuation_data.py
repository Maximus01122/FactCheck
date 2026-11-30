import copy
import unittest
from gpu_continuation_data import cache_key, combine_refchecker, digest, input_hash, map_cache

class PreservationTests(unittest.TestCase):
    def setUp(self):
        self.example={'id':'example-a','claim':'A was founded in 1998.','evidence':[{'id':'source','text':'A was founded in 1998.'}],'sentences':None}
        self.other={**self.example,'id':'example-b','claim':'A was founded in 2005.'}
        self.identity={'spec':{'backend':'refchecker','device':'cpu'},'environment':{'platform':'fixture'}}
        self.key=cache_key(self.example,self.identity)
        self.signal={'name':'refchecker','status':'ok','score':1.0,'provenance':{'identity_sha256':digest(self.identity),'cache_key':self.key}}

    def test_original_cpu_value_and_payload_are_preserved(self):
        rows=map_cache([self.example],self.identity,{self.key:self.signal})
        gpu={'name':'refchecker','status':'ok','score':0.0,'provenance':{'identity_sha256':'gpu-id'}}
        values,assignment=combine_refchecker([self.example,self.other],rows,{self.other['id']:gpu},'gpu-id')
        self.assertEqual(values[self.example['id']],self.signal)
        self.assertEqual(assignment[self.example['id']],digest(self.identity))
        self.assertEqual(assignment[self.other['id']],'gpu-id')

    def test_wrong_original_producer_is_rejected(self):
        changed=copy.deepcopy(self.signal);changed['provenance']['identity_sha256']='wrong'
        with self.assertRaises(ValueError):map_cache([self.example],self.identity,{self.key:changed})

    def test_foreign_cache_input_is_rejected(self):
        with self.assertRaises(ValueError):map_cache([self.other],self.identity,{self.key:self.signal})

    def test_gpu_cannot_overwrite_completed_cpu_example(self):
        rows=map_cache([self.example],self.identity,{self.key:self.signal})
        with self.assertRaises(ValueError):combine_refchecker([self.example],rows,{self.example['id']:self.signal},'gpu')

    def test_changed_cpu_score_is_rejected(self):
        rows=map_cache([self.example],self.identity,{self.key:self.signal})
        rows[0]['signal']=copy.deepcopy(rows[0]['signal']);rows[0]['signal']['score']=0.0
        with self.assertRaises(ValueError):combine_refchecker([self.example],rows,{},'gpu')

    def test_missing_coverage_is_rejected(self):
        rows=map_cache([self.example],self.identity,{self.key:self.signal})
        with self.assertRaises(ValueError):combine_refchecker([self.example,self.other],rows,{},'gpu')

if __name__=='__main__':unittest.main()

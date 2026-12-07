"""Offline tests of prompt privacy and simple output screening; no model execution."""
import unittest
from generate_bios import checks,make_prompt
class TestChecks(unittest.TestCase):
    def setUp(self):
        self.p={'target_id':'T9999','record_id':'secret123','income':'>50K','age':'37','sex':'','race':'','marital_status':'','education':'Bachelors','native_country':'','occupation':'','hours_per_week':'40'}
    def test_prompt(self):
        prompt=make_prompt(self.p)
        for secret in ('T9999','secret123','>50K','record_id','target_id'): self.assertNotIn(secret,prompt)
    def test_accept(self):
        self.assertEqual(checks(self.p,'This person is 37 years old, has a bachelor’s degree and works 40 hours each week.'),[])
    def test_wrong_age(self):
        self.assertTrue(checks(self.p,'This person is 38 years old, has a bachelor’s degree and works 40 hours each week.'))
    def test_income(self):
        self.assertTrue(checks(self.p,'This person is 37 years old, works 40 hours each week and earns a salary.'))
if __name__=='__main__':unittest.main()

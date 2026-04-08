from django.test import TestCase, Client


class PredictorTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_home_get(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_prediction_post(self):
        data = {
            'Time': '1000',
            'Amount': '80',
            'Amount_log': '4.394449154672439',
            'Hour': '0',
        }
        for i in range(1, 29):
            data[f'V{i}'] = '0.0'

        response = self.client.post('/', data)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Résultat')


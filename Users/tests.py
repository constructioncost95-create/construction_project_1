import json

from django.test import Client, TestCase
from django.urls import reverse

from Users.models import PredictionHistory, userRegisteredTable


class MLOpsWorkflowTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.user = userRegisteredTable.objects.create(
            name="Alice Builder",
            email="alice@example.com",
            loginid="alice01",
            mobile="9876543210",
            password="StrongPassword@1",
            status="Active",
        )

    def test_health_endpoint(self):
        res = self.client.get(reverse("health"))
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("hf_api_url", body)

    def test_public_pages_load(self):
        for route in ("index", "userLoginForm", "adminLoginForm", "userRegisterForm"):
            res = self.client.get(reverse(route))
            self.assertEqual(res.status_code, 200, f"Failed route {route}")

    def test_authenticated_user_pages_and_save_prediction(self):
        login_res = self.client.post(
            reverse("userLoginCheck"),
            {"username": "alice01", "password": "StrongPassword@1"},
        )
        self.assertEqual(login_res.status_code, 302)

        for route in ("userHome", "analytics", "training", "prediction", "prediction_history"):
            res = self.client.get(reverse(route))
            self.assertEqual(res.status_code, 200, f"Failed auth route {route}")

        payload = {
            "month": 6,
            "year": 2026,
            "market_growth": 5.4,
            "clients": 50,
            "projects": 25,
            "project_size": 3200.0,
            "production": 9000.0,
            "inventory": 2200.0,
            "weather_condition": "Sunny",
            "supplier_delay_days": 2,
            "fuel_price": 102.0,
            "labor_availability": 88.0,
            "predicted_demand": 18500.5,
            "safety_stock_buffer": 2405.07,
            "recommended_order": 18705.57,
            "stock_status": "Critical Deficit",
            "model_used": "LightGBM Regressor",
            "top_shap_factors": [
                {"feature": "Concrete_Production", "value": 9000.0, "shap_impact": 4210.5}
            ],
            "top_lime_factors": [
                {"rule": "Concrete_Production > 6500", "weight": 3980.2}
            ],
        }
        save_res = self.client.post(
            reverse("save_prediction"),
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(save_res.status_code, 200)
        saved = save_res.json()
        self.assertEqual(saved["status"], "saved")
        self.assertEqual(PredictionHistory.objects.count(), 1)

        # Verify PDF report endpoint (200 with reportlab installed, 501 if absent)
        pdf_res = self.client.get(saved["pdf_url"])
        self.assertIn(pdf_res.status_code, (200, 501))
        if pdf_res.status_code == 200:
            self.assertEqual(pdf_res["Content-Type"], "application/pdf")

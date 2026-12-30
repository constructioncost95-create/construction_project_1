import json

from django.test import Client, TestCase
from django.urls import reverse

from Users.models import InferenceLog, PredictionHistory, userRegisteredTable
from Users.monitoring import compute_psi, compute_z_shift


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

    def test_public_pages_and_mlops_dashboards_load(self):
        for route in (
            "index",
            "userLoginForm",
            "adminLoginForm",
            "userRegisterForm",
            "pipeline_status",
            "monitoring_dashboard",
        ):
            res = self.client.get(reverse(route))
            self.assertEqual(res.status_code, 200, f"Failed route {route}")

        mon_api = self.client.get(reverse("monitoring_api"))
        self.assertEqual(mon_api.status_code, 200)
        mon_body = mon_api.json()
        self.assertIn("baseline", mon_body)
        self.assertIn("traffic", mon_body)
        self.assertIn("drift_rows", mon_body)

    def test_registration_hashes_password_and_allows_login(self):
        reg_res = self.client.post(
            reverse("userRegisterCheck"),
            {
                "name": "Bob Engineer",
                "email": "bob@example.com",
                "loginId": "bobeng01",
                "mobile": "9123456789",
                "password": "BobPassword@1",
            },
        )
        self.assertEqual(reg_res.status_code, 200)
        bob = userRegisteredTable.objects.get(loginid="bobeng01")
        self.assertNotEqual(bob.password, "BobPassword@1")
        self.assertTrue(bob.password.startswith("pbkdf2_"))

        bob.status = "Active"
        bob.save()

        login_res = self.client.post(
            reverse("userLoginCheck"),
            {"username": "bobeng01", "password": "BobPassword@1"},
        )
        self.assertEqual(login_res.status_code, 302)

    def test_pure_python_drift_metrics(self):
        psi_same = compute_psi([0.5, 0.5], [0.0, 5.0, 10.0], [1.0, 2.0, 6.0, 8.0])
        self.assertAlmostEqual(psi_same, 0.0, places=3)

        psi_shifted = compute_psi([0.5, 0.5], [0.0, 5.0, 10.0], [7.0, 8.0, 9.0, 9.5])
        self.assertGreater(psi_shifted, 0.25)

        z_val = compute_z_shift(100.0, 10.0, [120.0, 120.0])
        self.assertAlmostEqual(z_val, 2.0, places=3)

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
            "model_version": "v1.0.0",
            "latency_ms": 142.5,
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
        self.assertEqual(InferenceLog.objects.count(), 1)
        log = InferenceLog.objects.first()
        self.assertEqual(log.model_version, "v1.0.0")
        self.assertAlmostEqual(log.latency_ms, 142.5, places=1)
        self.assertEqual(log.features["Concrete_Production"], 9000.0)

        # Monitoring API should reflect the logged inference
        mon_res = self.client.get(reverse("monitoring_api"))
        self.assertEqual(mon_res.status_code, 200)
        mon_data = mon_res.json()
        self.assertEqual(mon_data["traffic"]["total_inferences"], 1)
        self.assertEqual(len(mon_data["evidently_rows"]), 1)

        # Verify PDF report endpoint (200 with reportlab installed, 501 if absent)
        pdf_res = self.client.get(saved["pdf_url"])
        self.assertIn(pdf_res.status_code, (200, 501))
        if pdf_res.status_code == 200:
            self.assertEqual(pdf_res["Content-Type"], "application/pdf")

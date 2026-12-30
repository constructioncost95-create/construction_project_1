import re
from django.core.exceptions import ValidationError
from django.db import models


def validate_name(value):
    if not re.fullmatch(r'[A-Za-z\s]{3,50}', value):
        raise ValidationError("Name must be 3-50 characters, letters and spaces only.")


def validate_mobile(value):
    if not re.fullmatch(r'\d{10}', value):
        raise ValidationError("Mobile number must be exactly 10 digits.")


def validate_password(value):
    if not re.fullmatch(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,}$', value):
        raise ValidationError(
            "Password must be at least 8 characters long and include uppercase, lowercase, digit, and special character."
        )


class userRegisteredTable(models.Model):
    name = models.CharField(max_length=50, validators=[validate_name])
    email = models.EmailField(unique=True)
    loginid = models.CharField(max_length=30, unique=True)
    mobile = models.CharField(max_length=10, validators=[validate_mobile])
    password = models.CharField(max_length=128, validators=[validate_password])
    status = models.CharField(max_length=20, default='waiting')

    def __str__(self):
        return f"{self.name} ({self.loginid})"


class PredictionHistory(models.Model):
    """Stores material stock forecast summaries and XAI explanations returned by HF Space."""

    user = models.ForeignKey(
        userRegisteredTable,
        on_delete=models.CASCADE,
        related_name='predictions',
    )
    month = models.IntegerField()
    year = models.IntegerField()
    market_growth = models.FloatField()
    clients = models.IntegerField()
    projects = models.IntegerField()
    project_size = models.FloatField()
    production = models.FloatField()
    inventory = models.FloatField()
    weather_condition = models.CharField(max_length=20, default='Sunny')
    supplier_delay_days = models.IntegerField(default=2)
    fuel_price = models.FloatField(default=100.0)
    labor_availability = models.FloatField(default=85.0)
    predicted_demand = models.FloatField()
    safety_stock_buffer = models.FloatField(default=0.0)
    recommended_order = models.FloatField(default=0.0)
    stock_status = models.CharField(max_length=50, default='Optimal Stock')
    model_used = models.CharField(max_length=100, default='LightGBM Regressor')
    model_version = models.CharField(max_length=50, default='v1.0.0')
    top_shap_factors = models.JSONField(default=list, blank=True)
    top_lime_factors = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.user.loginid} | {self.month}/{self.year} -> {self.predicted_demand:.2f} Tons"


class InferenceLog(models.Model):
    """Lightweight inference telemetry log used for pure-Python PSI/Z-shift & Evidently drift."""

    user = models.ForeignKey(
        userRegisteredTable,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='inference_logs',
    )
    model_version = models.CharField(max_length=50, default='v1.0.0')
    predicted_demand = models.FloatField(default=0.0)
    latency_ms = models.FloatField(default=0.0)
    status = models.CharField(max_length=20, default='ok')
    stock_status = models.CharField(max_length=50, default='Optimal Stock')
    features = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model_version} | {self.status} | {self.latency_ms:.1f} ms"

import csv
import io
import json
import os
from html import escape

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.hashers import check_password, identify_hasher
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST

from .forms import UserRegistrationForm
from .models import InferenceLog, PredictionHistory, userRegisteredTable
from .monitoring import build_monitoring_snapshot, load_baseline_metadata


def _current_user(request):
    user_id = request.session.get('id')
    if not user_id:
        return None
    return userRegisteredTable.objects.filter(id=user_id, status='Active').first()


def userRegisterCheck(request):
    if request.method == "POST":
        post_data = request.POST.copy()
        if not post_data.get("loginid") and post_data.get("loginId"):
            post_data["loginid"] = post_data.get("loginId")

        form = UserRegistrationForm(post_data)
        if form.is_valid():
            form.save()
            messages.success(request, 'Registration successful! Please wait for admin approval.')
            return render(request, "userRegisterForm.html")

        error_messages = []
        for field, errors in form.errors.items():
            for error in errors:
                error_messages.append(f"{field.capitalize()}: {error}")
        return render(request, "userRegisterForm.html", {"messages": error_messages})

    return render(request, "userRegisterForm.html")


def _verify_user_password(raw_password: str, stored_password: str) -> bool:
    """Verify hashed password with fallback for legacy/test unhashed rows."""
    try:
        identify_hasher(stored_password)
        return check_password(raw_password, stored_password)
    except ValueError:
        return raw_password == stored_password


def userLoginCheck(request):
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')

        try:
            user = userRegisteredTable.objects.get(loginid=username)
            if not _verify_user_password(password, user.password):
                raise userRegisteredTable.DoesNotExist
            if user.status == 'Active':
                request.session['id'] = user.id
                request.session['name'] = user.name
                request.session['email'] = user.email
                return redirect('userHome')
            messages.error(request, 'Status not activated. Please wait for admin approval.')
            return render(request, 'userLoginForm.html')
        except userRegisteredTable.DoesNotExist:
            messages.error(request, 'Invalid details. Please enter credentials carefully or register.')
            return render(request, 'userLoginForm.html')
    return render(request, 'userLoginForm.html')


def userHome(request):
    user = _current_user(request)
    if not user:
        return render(request, 'userLoginForm.html')

    recent_predictions = PredictionHistory.objects.filter(user=user)[:5]
    total_predictions = PredictionHistory.objects.filter(user=user).count()
    return render(request, 'users/userHome.html', {
        'hf_api_url': settings.HF_API_URL,
        'recent_predictions': recent_predictions,
        'total_predictions': total_predictions,
    })


def _load_metrics_tables_html():
    """Read training_metrics.csv using Python stdlib csv (zero pandas dependency)."""
    metrics_path = os.path.join(settings.MEDIA_ROOT, 'training_metrics.csv')
    if not os.path.exists(metrics_path):
        return None, None, []

    existing_rows = []
    proposed_rows = []
    all_rows = []
    with open(metrics_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        for row in reader:
            all_rows.append(row)
            model_name = row.get(headers[0], '') if headers else ''
            if 'random forest' in model_name.lower():
                existing_rows.append(row)
            else:
                proposed_rows.append(row)

    def to_html(rows, css_class):
        if not rows or not headers:
            return None
        ths = ''.join(f'<th>{escape(h)}</th>' for h in headers)
        trs = []
        for r in rows:
            tds = []
            for h in headers:
                val = r.get(h, '')
                try:
                    num = float(val)
                    formatted = f'{num:.6f}' if 'r2' in h.lower() else f'{num:.2f}'
                except (ValueError, TypeError):
                    formatted = str(val)
                tds.append(f'<td>{escape(formatted)}</td>')
            trs.append(f'<tr>{"".join(tds)}</tr>')
        return (
            f'<table class="table {css_class}">'
            f'<thead><tr>{ths}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody>'
            f'</table>'
        )

    return (
        to_html(existing_rows, 'table-existing'),
        to_html(proposed_rows, 'table-proposed'),
        all_rows,
    )


def training(request):
    user = _current_user(request)
    if not user:
        return render(request, 'userLoginForm.html')

    results_existing, results_proposed, _ = _load_metrics_tables_html()

    return render(request, 'users/training.html', {
        'hf_api_url': settings.HF_API_URL,
        'results_existing': results_existing,
        'results_proposed': results_proposed,
        'comparison_bar': os.path.join(settings.MEDIA_URL, 'comparison_bar.png'),
        'comparison_graph': os.path.join(settings.MEDIA_URL, 'accuracy_comparison.png'),
        'heatmap_graph': os.path.join(settings.MEDIA_URL, 'correlation_heatmap.png'),
        'feature_graph': os.path.join(settings.MEDIA_URL, 'feature_importance.png'),
        'predicted_graph': os.path.join(settings.MEDIA_URL, 'actual_vs_predicted.png'),
        'mae_graph': os.path.join(settings.MEDIA_URL, 'mae_comparison.png'),
        'rmse_graph': os.path.join(settings.MEDIA_URL, 'rmse_comparison.png'),
    })


def analytics(request):
    user = _current_user(request)
    if not user:
        return render(request, 'userLoginForm.html')

    return render(request, 'users/analytics.html', {
        'hf_api_url': settings.HF_API_URL,
    })


def prediction(request):
    user = _current_user(request)
    if not user:
        return render(request, 'userLoginForm.html')

    recent_predictions = PredictionHistory.objects.filter(user=user)[:6]
    return render(request, 'users/prediction.html', {
        'hf_api_url': settings.HF_API_URL,
        'recent_predictions': recent_predictions,
    })


WEATHER_ENCODE = {'cloudy': 0.0, 'rainy': 1.0, 'sunny': 2.0, '0': 0.0, '1': 1.0, '2': 2.0}


def _extract_feature_vector(data: dict) -> dict:
    weather_raw = str(data.get('weather_condition', 'Sunny')).strip().lower()
    return {
        'Month': float(data['month']),
        'Year': float(data['year']),
        'Market_Growth_Percentage': float(data['market_growth']),
        'Cement_Variability': float(data.get('cement_variability', 40.0)),
        'Aggregates_Variability': float(data.get('aggregates_variability', 30.0)),
        'Number_of_Clients': float(data['clients']),
        'Total_Projects': float(data['projects']),
        'Average_Project_Size': float(data['project_size']),
        'Delivery_Time': float(data.get('delivery_time', 5.0)),
        'Average_Price': float(data.get('average_price', 6500.0)),
        'Early_Delivery_Percentage': float(data.get('early_delivery', 75.0)),
        'Delayed_Delivery_Percentage': float(data.get('delayed_delivery', 15.0)),
        'Weather_Condition': WEATHER_ENCODE.get(weather_raw, 2.0),
        'Fuel_Price': float(data.get('fuel_price', 100.0)),
        'Supplier_Delay_Days': float(data.get('supplier_delay_days', 2)),
        'Labor_Availability': float(data.get('labor_availability', 85.0)),
        'Inventory_Level': float(data['inventory']),
        'Concrete_Production': float(data['production']),
    }


@require_POST
def save_prediction(request):
    """Persist prediction + XAI summary and InferenceLog telemetry from browser HF Space inference."""
    user = _current_user(request)
    if not user:
        return JsonResponse({'error': 'Authentication required.'}, status=401)

    try:
        data = json.loads(request.body.decode('utf-8'))
    except Exception:
        return JsonResponse({'error': 'Invalid JSON payload.'}, status=400)

    try:
        model_version = str(data.get('model_version') or load_baseline_metadata().get('model_version', 'v1.0.0'))
        latency_ms = float(data.get('latency_ms', 0.0))
        feature_vector = _extract_feature_vector(data)

        record = PredictionHistory.objects.create(
            user=user,
            month=int(data['month']),
            year=int(data['year']),
            market_growth=float(data['market_growth']),
            clients=int(data['clients']),
            projects=int(data['projects']),
            project_size=float(data['project_size']),
            production=float(data['production']),
            inventory=float(data['inventory']),
            weather_condition=str(data.get('weather_condition', 'Sunny')),
            supplier_delay_days=int(data.get('supplier_delay_days', 2)),
            fuel_price=float(data.get('fuel_price', 100.0)),
            labor_availability=float(data.get('labor_availability', 85.0)),
            predicted_demand=float(data['predicted_demand']),
            safety_stock_buffer=float(data.get('safety_stock_buffer', 0.0)),
            recommended_order=float(data.get('recommended_order', 0.0)),
            stock_status=str(data.get('stock_status', 'Optimal Stock')),
            model_used=str(data.get('model_used', 'LightGBM Regressor')),
            model_version=model_version,
            top_shap_factors=data.get('top_shap_factors', [])[:8],
            top_lime_factors=data.get('top_lime_factors', [])[:8],
        )

        InferenceLog.objects.create(
            user=user,
            model_version=model_version,
            predicted_demand=record.predicted_demand,
            latency_ms=latency_ms,
            status='ok',
            stock_status=record.stock_status,
            features=feature_vector,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return JsonResponse({'error': f'Missing or invalid field: {exc}'}, status=400)

    return JsonResponse({
        'status': 'saved',
        'id': record.id,
        'model_version': record.model_version,
        'created_at': record.created_at.strftime('%Y-%m-%d %H:%M UTC'),
        'pdf_url': reverse('download_report', args=[record.id]),
    })


def pipeline_status(request):
    """Live MLOps pipeline status view (data validation, MLflow, HF Space, CI/CD, monitoring)."""
    metadata = load_baseline_metadata()
    return render(request, 'pipeline.html', {
        'hf_api_url': settings.HF_API_URL,
        'github_repo': settings.GITHUB_REPO,
        'metadata': metadata,
    })


def monitoring_dashboard(request):
    """Model monitoring & drift dashboard (pure-Python PSI/Z-shift + Evidently AI trigger)."""
    snapshot = build_monitoring_snapshot()
    return render(request, 'monitoring.html', {
        'hf_api_url': settings.HF_API_URL,
        'snapshot': snapshot,
    })


def monitoring_api(request):
    """JSON monitoring endpoint consumed by /pipeline/ and /monitoring/."""
    return JsonResponse(build_monitoring_snapshot())


def prediction_history(request):
    user = _current_user(request)
    if not user:
        return render(request, 'userLoginForm.html')

    records = PredictionHistory.objects.filter(user=user)
    return render(request, 'users/history.html', {
        'records': records,
        'hf_api_url': settings.HF_API_URL,
    })


def download_report(request, pk: int):
    """Generate a PDF Material Stock & Explainable AI optimization report via ReportLab."""
    user = _current_user(request)
    if not user:
        return render(request, 'userLoginForm.html')

    record = get_object_or_404(PredictionHistory, pk=pk, user=user)

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        return HttpResponse(
            'reportlab is not installed in this environment. Install requirements.txt to enable PDF reports.',
            status=501,
            content_type='text/plain',
        )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'StockTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor('#cc5200'),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        'StockH2',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=colors.HexColor('#0a0f1d'),
        spaceBefore=12,
        spaceAfter=6,
    )

    elements = [
        Paragraph('StockOptim AI — Material Demand & XAI Optimization Report', title_style),
        Paragraph(
            f'Engineer: <b>{escape(user.name)}</b> ({escape(user.loginid)}) &nbsp;|&nbsp; '
            f'Generated: {record.created_at.strftime("%Y-%m-%d %H:%M UTC")} &nbsp;|&nbsp; '
            f'Model: {escape(record.model_used)}',
            styles['Normal'],
        ),
        Spacer(1, 12),
    ]

    # Forecast summary table
    elements.append(Paragraph('1. Forecast & Procurement Summary', h2_style))
    summary_data = [
        ['Metric', 'Value'],
        ['Forecast Period', f'{record.month}/{record.year}'],
        ['Predicted Material Demand', f'{record.predicted_demand:,.2f} Tons'],
        ['Current Inventory Level', f'{record.inventory:,.2f} Tons'],
        ['Safety Stock Buffer', f'{record.safety_stock_buffer:,.2f} Tons'],
        ['Recommended Order Quantity', f'{record.recommended_order:,.2f} Tons'],
        ['Stock Status', record.stock_status],
    ]
    summary_table = Table(summary_data, colWidths=[230, 260])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0a0f1d')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(summary_table)

    # Site parameters
    elements.append(Paragraph('2. Site & Logistics Input Parameters', h2_style))
    input_data = [
        ['Parameter', 'Value', 'Parameter', 'Value'],
        ['Market Growth %', f'{record.market_growth}%', 'Weather Condition', record.weather_condition],
        ['Active Clients', str(record.clients), 'Supplier Delay Days', f'{record.supplier_delay_days} days'],
        ['Total Projects', str(record.projects), 'Fuel Price Index', f'{record.fuel_price}'],
        ['Avg Project Size', f'{record.project_size:,.1f} m²', 'Labor Availability', f'{record.labor_availability}%'],
        ['Concrete Production', f'{record.production:,.1f} m³', 'Report ID', f'#{record.id}'],
    ]
    input_table = Table(input_data, colWidths=[130, 115, 130, 115])
    input_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ff6b00')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(input_table)

    # SHAP Factors
    if record.top_shap_factors:
        elements.append(Paragraph('3. Explainable AI — Top SHAP Feature Drivers', h2_style))
        shap_rows = [['Feature', 'Input Value', 'SHAP Impact (Tons)']]
        for item in record.top_shap_factors:
            shap_rows.append([
                str(item.get('feature', '')),
                str(item.get('value', '')),
                f"{float(item.get('shap_impact', 0.0)):+.2f}",
            ])
        shap_table = Table(shap_rows, colWidths=[220, 130, 140])
        shap_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#12182b')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('PADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(shap_table)

    # LIME Factors
    if record.top_lime_factors:
        elements.append(Paragraph('4. Explainable AI — Top LIME Local Surrogate Rules', h2_style))
        lime_rows = [['Condition Rule', 'Local Weight (Tons)']]
        for item in record.top_lime_factors:
            lime_rows.append([
                str(item.get('rule', '')),
                f"{float(item.get('weight', 0.0)):+.2f}",
            ])
        lime_table = Table(lime_rows, colWidths=[350, 140])
        lime_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#065f46')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('PADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(lime_table)

    doc.build(elements)
    buf.seek(0)
    response = HttpResponse(buf.getvalue(), content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="stock_optimization_report_{record.id}.pdf"'
    return response

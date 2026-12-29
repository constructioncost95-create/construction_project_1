from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render


def index(request):
    return render(request, 'index.html')


def adminLoginForm(request):
    return render(request, 'adminLoginForm.html')


def userLoginForm(request):
    return render(request, 'userLoginForm.html')


def userRegisterForm(request):
    return render(request, 'userRegisterForm.html')


def health(request):
    """Lightweight health check endpoint for UptimeRobot and CI/CD verification."""
    return JsonResponse({
        'status': 'ok',
        'service': 'stockoptim-django',
        'hf_api_url': settings.HF_API_URL,
    })

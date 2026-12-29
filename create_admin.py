"""Idempotent script to create or update the Django superuser from env vars."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env')

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Predictive_Model_to_Optimize_Material_Stock.settings')

import django  # noqa: E402

django.setup()

from django.contrib.auth import get_user_model  # noqa: E402


def main():
    User = get_user_model()
    username = os.environ.get('ADMIN_USERNAME', 'admin')
    email = os.environ.get('ADMIN_EMAIL', 'admin@stockoptim.local')
    password = os.environ.get('ADMIN_PASSWORD')

    if not password:
        raise SystemExit('ERROR: Set ADMIN_PASSWORD environment variable before running create_admin.py.')

    user, created = User.objects.get_or_create(username=username, defaults={'email': email})
    user.email = email
    user.is_staff = True
    user.is_superuser = True
    user.set_password(password)
    user.save()
    action = 'Created' if created else 'Updated'
    print(f'{action} Django superuser "{username}".')


if __name__ == '__main__':
    main()

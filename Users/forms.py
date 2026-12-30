"""Forms for user registration with PBKDF2 password hashing."""

from django import forms
from django.contrib.auth.hashers import make_password

from .models import userRegisteredTable


class UserRegistrationForm(forms.ModelForm):
    class Meta:
        model = userRegisteredTable
        fields = ['name', 'email', 'loginid', 'mobile', 'password']

    def save(self, commit: bool = True):
        instance = super().save(commit=False)
        instance.password = make_password(self.cleaned_data['password'])
        if commit:
            instance.save()
        return instance

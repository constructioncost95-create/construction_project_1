from django.contrib import messages
from django.shortcuts import get_object_or_404, render
from django.views.decorators.cache import cache_control

from Users.models import PredictionHistory, userRegisteredTable


@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def adminHome(request):
    if not request.session.get('admin'):
        return render(request, 'adminLoginForm.html')
    return render(request, 'admin/adminHome.html', {
        'total_users': userRegisteredTable.objects.count(),
        'active_users': userRegisteredTable.objects.filter(status='Active').count(),
        'pending_users': userRegisteredTable.objects.filter(status='waiting').count(),
        'total_predictions': PredictionHistory.objects.count(),
    })


def adminLoginCheck(request):
    if request.method == "POST":
        username = request.POST.get('adminUsername')
        adminPassword = request.POST.get('adminPassword')

        if adminPassword == "admin" and username == 'admin':
            request.session['admin'] = True
            return adminHome(request)
        messages.error(request, 'Invalid details')
        return render(request, 'adminLoginForm.html')
    return render(request, 'adminLoginForm.html')


def userList(request):
    if not request.session.get('admin'):
        return render(request, 'adminLoginForm.html')
    users = userRegisteredTable.objects.all()
    return render(request, 'admin/userList.html', {'users': users})


def log(request):
    request.session.flush()
    return render(request, 'index.html')


def activate_user(request):
    if not request.session.get('admin'):
        return render(request, 'adminLoginForm.html')

    user_id = request.GET.get('id')
    user = get_object_or_404(userRegisteredTable, id=user_id)
    user.status = 'Active'
    user.save()
    users = userRegisteredTable.objects.all()
    return render(request, 'admin/userList.html', {'users': users})


def deactivate_user(request):
    if not request.session.get('admin'):
        return render(request, 'adminLoginForm.html')

    user_id = request.GET.get('id')
    user = get_object_or_404(userRegisteredTable, id=user_id)
    user.status = 'Inactive'
    user.save()
    users = userRegisteredTable.objects.all()
    return render(request, 'admin/userList.html', {'users': users})


def delete_user(request):
    if not request.session.get('admin'):
        return render(request, 'adminLoginForm.html')

    user_id = request.GET.get('id')
    user = get_object_or_404(userRegisteredTable, id=user_id)
    user.delete()
    users = userRegisteredTable.objects.all()
    return render(request, 'admin/userList.html', {'users': users})

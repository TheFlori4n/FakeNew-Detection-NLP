from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/verify/", views.verify_api, name="verify_api"),
    path("api/verify/stream/", views.verify_stream, name="verify_stream"),
]

from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
import numpy as np
from .ml_model import predict_transaction


@csrf_exempt
def home(request):
    result = None
    error = None

    if request.method == 'POST':
        try:
            data = {k: float(v) for k, v in request.POST.items() if k != 'csrfmiddlewaretoken'}
            if 'Amount_log' not in data and 'Amount' in data:
                data['Amount_log'] = np.log1p(data['Amount'])
            if 'Hour' not in data and 'Time' in data:
                data['Hour'] = (data['Time'] // 3600) % 24

            result = predict_transaction(data)
        except Exception as e:
            error = str(e)

    return render(request, 'predictor/form.html', {'result': result, 'error': error})

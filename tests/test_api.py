import io
import json
from PIL import Image
from fastapi.testclient import TestClient
from ecowatch.app import app
from ecowatch.demo import demo_document
from ecowatch.inference import InferenceError

client = TestClient(app)


def image_bytes():
    b = io.BytesIO()
    Image.new('RGB', (32, 32), 'green').save(b, 'JPEG')
    return b.getvalue()


def test_demo_and_summary():
    assert client.get('/').status_code == 200
    data = client.get('/api/demo').json()
    assert data['source'] == 'demo'
    result = client.post('/api/summary', json={'rows':data['rows']})
    assert result.status_code == 200 and result.json()['metrics']['images'] == 18


def test_import():
    r = client.post('/api/import', files={'file':('demo.json',json.dumps(demo_document()),'application/json')})
    assert r.status_code == 200 and r.json()['source'] == 'demo'
    assert client.post('/api/import', files={'file':('bad.json',b'{}')}).status_code == 400


def test_upload_contract(monkeypatch):
    # Это тест адаптера и API, а не проверка качества настоящей модели.
    def fake(images, output, country):
        assert country == 'RUS'
        assert (images/'frame_0000.jpg').exists()
        return {'predictions':[{'filepath':str(images/'frame_0000.jpg'),'detections':[]}]} 
    monkeypatch.setattr('ecowatch.app.run_speciesnet', fake)
    r = client.post('/api/analyze', files={'files':('test.jpg',image_bytes(),'image/jpeg')},data={'country':'rus','camera':'test','date':'2026-12-01'})
    assert r.status_code == 200, r.text
    row = r.json()['rows'][0]
    assert row['file']=='test.jpg' and row['date']=='2026-12-01'
    assert row['preview'].startswith('data:image/jpeg;base64,')


def test_invalid_image_and_failure(monkeypatch):
    assert client.post('/api/analyze',files={'files':('bad.jpg',b'not an image')}).status_code == 400
    def fail(*args):
        raise InferenceError('Ошибка загрузки модели')
    monkeypatch.setattr('ecowatch.app.run_speciesnet',fail)
    assert client.post('/api/analyze',files={'files':('a.jpg',image_bytes())}).status_code==503


def test_missing_prediction(monkeypatch):
    monkeypatch.setattr('ecowatch.app.run_speciesnet',lambda *args:{'predictions':[]})
    r = client.post('/api/analyze',files={'files':('a.jpg',image_bytes())})
    assert r.status_code==200 and r.json()['rows'][0]['failed']

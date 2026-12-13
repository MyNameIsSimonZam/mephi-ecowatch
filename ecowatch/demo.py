"""Синтетический набор для проверки интерфейса, НЕ результат ML-инференса."""


def demo_document():
    fox = 'demo;Mammalia;Carnivora;Canidae;Vulpes;vulpes;red fox'
    deer = 'demo;Mammalia;Artiodactyla;Cervidae;Capreolus;capreolus;roe deer'
    hare = 'demo;Mammalia;Lagomorpha;Leporidae;Lepus;europaeus;European hare'
    records = []
    # Заранее заданные сценарии: животные, пустые кадры, человек, транспорт,
    # неуверенная классификация и отказ модели. Никаких измеренных метрик ML.
    samples = [(fox, .95), (deer, .88), (fox, .92), (None, 0), ('human', .91),
               (hare, .81), (deer, .89), ('unknown', .42), (None, 0),
               ('vehicle', .86), (deer, .92), (fox, .87), ('error', 0),
               (None, 0), (hare, .78), (deer, .84), (fox, .91), (None, 0)]
    for i, (label, score) in enumerate(samples):
        pred = {'filepath': f'example_{i + 1:02d}.jpg',
                'date': f'2026-11-{1 + i // 3:02d}',
                'camera': 'Лес A' if i % 2 == 0 else 'Опушка B',
                'model_version': 'синтетический пример', 'detections': []}
        if label == 'error':
            pred['failures'] = ['DETECTOR']
        elif label:
            category = {'human': '2', 'vehicle': '3'}.get(label, '1')
            det = {'category': category, 'conf': .91 if label == 'unknown' else score,
                   'bbox': [.22, .30, .53, .45]}
            if category == '1':
                det['processed_classification'] = {'class': label, 'score': score}
            pred['detections'].append(det)
        records.append(pred)
    return {'info': {'format_version': '20261015', 'synthetic': True}, 'predictions': records}

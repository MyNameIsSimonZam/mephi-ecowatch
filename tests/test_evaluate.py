import pytest
from scripts.evaluate import evaluate
from ecowatch.demo import demo_document


def test_confusion_matrix():
    predictions = {'predictions': [{'filepath':name, 'detections':([{'category':'1','conf':.9}] if positive else [])}
        for name, positive in [('tp.jpg',True),('fp.jpg',True),('tn.jpg',False),('fn.jpg',False)]]}
    truth = {'tp.jpg':True,'fp.jpg':False,'tn.jpg':False,'fn.jpg':True,'missing.jpg':True}
    metrics = evaluate(predictions,truth)
    assert metrics['precision']==metrics['recall']==metrics['f1']==.5
    assert metrics['skipped']==1


def test_demo_is_not_validation():
    with pytest.raises(ValueError):
        evaluate(demo_document(),{})

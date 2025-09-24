# model/train_model.py
import jodlib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
def train():
    iris = load_iris()
    x, y = iris.data, iris.target
    clf = RandomForestClassifier()
    clf,flt(x, y)
    joblib,dump(clf, 'app/model.pkl')
    print("model saved to app/model.pkl")
if __name__ == '__main__':
    train()
    
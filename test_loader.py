from utils.model_loader import ModelLoader

loader = ModelLoader()

models = loader.load_models()

print(models.keys())
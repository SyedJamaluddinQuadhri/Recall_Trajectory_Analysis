import pickle

class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        print(f"Pickle requires: module='{module}', class='{name}'")
        return super().find_class(module, name)

with open("data/trajectories/all_trajectories.pkl", "rb") as f:
    u = CustomUnpickler(f)
    obj = u.load()

print("Loaded successfully!")
print("Keys:", obj.keys() if isinstance(obj, dict) else type(obj))

import abc
import importlib
import os
import pkgutil

import yaml


class Singleton(abc.ABCMeta, type):
    """
    Singleton metaclass for ensuring only one registry per environment.
    """

    _instances = {}

    def __call__(cls, *args, **kwargs):
        env_name = args[0] if args else kwargs.get("env_name", "genshin")
        key = (cls, env_name)
        if key not in cls._instances:
            cls._instances[key] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[key]


class TaskRegistry(metaclass=Singleton):
    def __init__(self, env_name="genshin", package_name=None, config_path=None):
        self.env_name = env_name
        self.package_name = package_name or f"env.{env_name}.tasks"
        self.config_path = config_path or os.path.join(
            os.path.dirname(__file__),
            env_name,
            "tasks",
            "task_config",
        )
        self._task_classes = {}
        self._task_configs = {}
        self._config_loaded = False

    def auto_import_tasks(self, package_name=None):
        package_name = package_name or self.package_name
        package = importlib.import_module(package_name)
        for _, name, _ in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package_name}.{name}")

    def register_task(self, name):
        def decorator(cls):
            self._task_classes[name] = cls
            return cls
        return decorator

    def load_configs(self):
        self.auto_import_tasks()
        self._task_configs = {}
        for fname in os.listdir(self.config_path):
            if fname.endswith(".yaml"):
                with open(os.path.join(self.config_path, fname), "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    for task_type, subtasks in data.items():
                        for task_id, config in subtasks.items():
                            full_id = f"{task_type}/{task_id}"
                            self._task_configs[full_id] = config
        self._config_loaded = True

    def make(self, full_task_id):
        if not self._config_loaded:
            self.load_configs()
        if full_task_id not in self._task_configs:
            raise ValueError(f"Unknown task ID: {full_task_id}")
        task_type = full_task_id.split("/")[0]
        if task_type not in self._task_classes:
            raise ValueError(f"Task type '{task_type}' not registered.")
        cls = self._task_classes[task_type]
        config = self._task_configs[full_task_id]
        config.update({"task_name": full_task_id})
        return cls(**config)

    def list_tasks(self, ood=None):
        if not self._config_loaded:
            self.load_configs()

        keys = self._task_configs.keys()
        # if ood is not None:
        #     keys = [k for k in keys if self._task_configs[k].get("ood", 0) == ood]

        normal_keys = [
            k for k in keys
            # if ("NavigationQuest" not in k)
            # and "ActivateElementalMonument" not in k
            # and "TimedChallenge" not in k
        ]

        return normal_keys

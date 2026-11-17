"""DRAM registration, including checkpoints saved before a type was recorded."""

from dataclasses import asdict, dataclass

import draccus

from ..storage.configuration_storage import StorageMemoryConfig


@dataclass
class ExternalStorageConfig(draccus.ChoiceRegistry):
    @classmethod
    def default_choice_name(cls):
        return "dram"

    @property
    def type(self) -> str:
        return self.get_choice_name(type(self))


@ExternalStorageConfig.register_subclass("dram")
@dataclass
class DRAMExternalStorageConfig(StorageMemoryConfig, ExternalStorageConfig):
    pass


def normalize_external_storage(config):
    if config is None or isinstance(config, ExternalStorageConfig):
        return config
    if isinstance(config, StorageMemoryConfig):
        return DRAMExternalStorageConfig(**asdict(config))
    if isinstance(config, dict):
        return draccus.decode(ExternalStorageConfig, config)
    raise TypeError(f"Unsupported DRAM configuration: {type(config).__name__}")

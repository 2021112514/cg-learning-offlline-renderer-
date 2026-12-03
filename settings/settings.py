import xml.sax
from dataclasses import dataclass
from typing import Literal
from parser import XMLHandler, tag


@dataclass
@tag()
class Screen:
    w: int = 640
    h: int = 480


@dataclass
@tag()
class Render:
    seed: int | None = None
    ssaa_sampling_times: int = 0
    monte_carlo_integration_sampling_times: int = 8
    min_reflection_time: int = 1
    max_reflection_time: int = 2
    reflection_probably: float = 0.8
    split: int = 1
    depth_layers: int = 4
    intersection_test_method: Literal['traverse', 'octree'] = 'traverse'
    octree_depth: int = 10


@dataclass
@tag()
class Resources:
    texture: str
    mesh: str


@dataclass
@tag()
class Settings:
    screen: Screen
    render: Render
    resources: Resources


def get_settings(path: str) -> Settings:
    parser = xml.sax.make_parser()
    handler = XMLHandler()
    parser.setContentHandler(handler)
    parser.parse(path)
    return handler.root
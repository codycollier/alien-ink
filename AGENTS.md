## Alien Ink Abstraction and Development Guidelines

### In the Abstract

* Alien Ink is a personal library for model training
* Model training is a form of creating artifacts


Models, Training, Curricula, and Data:

* A manifest is an abstract container of all the configuration variables for a model training run.
* Each manifest includes configuration for the model, dataset, trainer, hardware, schedule, etc.
* The zdeck is an archive of manifests for historical record or future reuse.
* Manifests are written in Alien Ink and stored in the zdeck.


Experiments:

* An xperiment is an abstract container for a research question and the work undertaken to investigate it.
* Each xperiment includes a description, methodology, references, and optionally a hypothesis and success criteria.
* An xperiment may involve one or more manifests, cases, and training runs.
* The xdeck is an archive of xperiment definitions for historical record or future reuse.
* Xperiments are written in Alien Ink and stored in the xdeck.
* Research artifacts, evidence, analysis, and conclusions are stored in research/.


### Development principles

* Clean, tight, and composable code
* Abstractions are explicit, modular, and difficult to misconfigure
* Functions are favored over classes or complex structures
* Each package and module are semantically well encapsulated


### Misc instruction

* Wrap research markdown files at 83 cols or fewer, for better readability
* Favor bullet lists of details when it works well, for better readability


### Starting points

* Hardware & runtimes -> [Mist workstation](docs/reference-mist.md) and [Google Colab](docs/reference-colab.md)
* Add a model family -> Start with `CausalLmArchConfig` and `build_model_from_scratch()` in `alien_ink/hf/model.py`.
* Add a dataset -> `alien_ink/hf/ds.py`
* Create a curriculum -> `alien_ink/hf/curriculum.py`
* Configure training -> `alien_ink/hf/manifest.py`
* Train a model -> Find a manifest with `python bin/zdeck.py list`, then run `python bin/zdeck.py run <manifest>`.
* Evaluate a model -> `bin/mist-eval-model-general.py`
* Create an experiment -> Run `python bin/xdeck.py new <name>`, then edit `alien_ink/xdeck/xperiments/<slug>/xperiment.py`.
* Run an experiment -> Find its slug with `python bin/xdeck.py list`, then run `python bin/xdeck.py run <slug>`.
* Review research findings -> `research/README.md`




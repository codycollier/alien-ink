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



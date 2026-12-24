# OcTorch

**A machine learning library for OpenComputers, written in Lua.**

OcTorch is an attempt at bringing machine learning concepts and tools to [OpenComputers](https://github.com/MightyPirates/OpenComputers) because why not.

The goal is to provide a familiar, modular API for working with tensors, datasets, neural networks and eventually machine learning models, all within the limitations of OpenComputers.

Yes, this means doing machine learning inside Minecraft.

## Features

OcTorch is still a work in progress.

- [x] Tensor implementation
- [ ] Dataset abstraction
- [ ] Neural network modules
- [ ] Loss functions
- [ ] Optimizers
- [ ] Model training
- [ ] Model serialization

Features and APIs are subject to change.

## Installation

OcTorch is intended to be distributed through OPPM (OpenPrograms Package Manager).

```sh
oppm register tunafysh/OcTorch
oppm install octorch
```

## Usage

OcTorch is designed around independently importable modules.

```lua
local torch = require("octorch")
local Tensor = require("octorch.tensor")
```

The main module will provide access to the library's functionality, while individual modules can also be imported separately.

## Project Structure

```text
src/
└── octorch/
    ├── init.lua
    ├── tensor.lua
    ├── dataset.lua
    └── utils.lua
```

More modules will be added as development progresses.

## Limitations

OpenComputers has some pretty significant hardware limitations.

Memory, processing power and storage are all restricted compared to a normal computer. OcTorch is being developed with those limitations in mind.

Don't expect to train a massive neural network on an OpenComputers computer anytime soon. Or do if youre crazy enough

## License


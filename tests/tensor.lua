local Tensor = require("octorch.tensor")

local tensor = Tensor.ones({2, 3})

assert(tensor:numel() == 6)
assert(tensor:dim() == 2)
assert(tensor:get(1, 1) == 1)

tensor:set(2, 3, 42)
assert(tensor:get(2, 3) == 42)

print("Tensor tests passed!")
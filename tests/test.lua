local Tensor = require("octorch.tensor")

local tensor = Tensor.ones({2, 2, 2})

require("octorch.utils").print_tensor(tensor)

local Tensor = {}
Tensor.__index = Tensor

--[[ Utility functions ]]--

-- Calculates the total number of elements represented by a shape.
local function shape_numel(shape)
    local count = 1

    for _, dimension in ipairs(shape) do
        count = count * dimension
    end

    return count
end

-- Converts multidimensional coordinates into a flat table index.
-- Uses row-major ordering, where the last dimension changes fastest.
local function calculate_index(shape, indices)
    if #indices ~= #shape then
        error("Incorrect number of indices.")
    end

    local index = 1
    local stride = 1

    -- Traverse dimensions backwards to calculate each coordinate's offset.
    for i = #shape, 1, -1 do
        local coordinate = indices[i]

        if type(coordinate) ~= "number"
            or coordinate % 1 ~= 0
            or coordinate < 1
            or coordinate > shape[i] then
            error("Index out of bounds.")
        end

        index = index + (coordinate - 1) * stride
        stride = stride * shape[i]
    end

    return index
end

-- Creates a new tensor filled with the specified value.
local function create_filled(shape, value)
    local data = {}

    for i = 1, shape_numel(shape) do
        data[i] = value
    end

    ---@diagnostic disable-next-line: type-undefined-field
    return Tensor.new(data, shape)
end

-- Creates an independent copy of a sequential table.
local function copy_table(source)
    local result = {}

    for i, value in ipairs(source) do
        result[i] = value
    end

    return result
end

-- Applies an operation to two tensors or a tensor and a scalar.
-- Tensor operands must have identical shapes.
local function apply_elementwise(a, b, operation)
    local result = {}

    if getmetatable(a) == Tensor then
        if getmetatable(b) == Tensor then
            -- Broadcasting is not supported yet.
            if #a.shape ~= #b.shape then
                error("Tensor dimensions must match.")
            end

            for i, dimension in ipairs(a.shape) do
                if dimension ~= b.shape[i] then
                    error("Tensor shapes must match.")
                end
            end

            -- Apply the operation to corresponding elements.
            for i, value in ipairs(a.data) do
                result[i] = operation(value, b.data[i])
            end

            ---@diagnostic disable-next-line: type-undefined-field
            return Tensor.new(result, copy_table(a.shape))
        elseif type(b) == "number" then
            -- Apply the scalar operation to every element.
            for i, value in ipairs(a.data) do
                result[i] = operation(value, b)
            end

            ---@diagnostic disable-next-line: type-undefined-field
            return Tensor.new(result, copy_table(a.shape))
        end
    end

    error("Expected a tensor or number.")
end

--[[ Validation functions ]]--

-- Ensures tensor data is a table containing only numbers.
local function validate_data(data)
    if type(data) ~= "table" then
        error("Tensor data must be a table.")
    end

    for _, value in ipairs(data) do
        if type(value) ~= "number" then
            error("Tensor data must contain only numbers.")
        end
    end
end

-- Ensures every dimension is a positive integer.
local function validate_shape(shape)
    if type(shape) ~= "table" then
        error("Tensor shape must be a table.")
    end

    for _, dimension in ipairs(shape) do
        if type(dimension) ~= "number"
            or dimension % 1 ~= 0
            or dimension < 1 then
            error("Tensor dimensions must be positive integers.")
        end
    end
end

--[[ Construction ]]--

-- Creates a tensor from existing data and a specified shape.
function Tensor.new(data, shape)
    validate_data(data)
    validate_shape(shape)

    if #data ~= shape_numel(shape) then
        error("Mismatch between data count and shape.")
    end

    local self = {
        data = copy_table(data),
        shape = copy_table(shape),
        ndim = #shape
    }

    return setmetatable(self, Tensor)
end

-- Creates a tensor containing only zeros.
function Tensor.zeros(shape)
    validate_shape(shape)
    return create_filled(shape, 0)
end

-- Creates a tensor containing only ones.
function Tensor.ones(shape)
    validate_shape(shape)
    return create_filled(shape, 1)
end

-- Creates a tensor filled with a user-provided value.
function Tensor.full(shape, value)
    validate_shape(shape)

    if type(value) ~= "number" then
        error("Fill value must be a number.")
    end

    return create_filled(shape, value)
end

-- Creates a tensor from a flat Lua table.
function Tensor.from_table(data, shape)
    validate_data(data)
    validate_shape(shape)

    return Tensor.new(data, shape)
end

--[[ Inspection ]]--

-- Returns the total number of elements in the tensor.
function Tensor:numel()
    return shape_numel(self.shape)
end

-- Returns the number of dimensions.
function Tensor:dim()
    return self.ndim
end

-- Returns the size of a specific dimension or the entire shape.
function Tensor:size(dim)
    if dim then
        if type(dim) ~= "number"
            or dim % 1 ~= 0
            or dim < 1
            or dim > self.ndim then
            error("Invalid dimension.")
        end

        return self.shape[dim]
    end

    return copy_table(self.shape)
end

-- Determines whether the tensor represents a scalar.
function Tensor:is_scalar()
    return self.ndim == 0
end

--[[ Indexing ]]--

-- Retrieves an element using a flattened index or multidimensional coordinates.
function Tensor:get(...)
    local args = {...}

    -- A single argument accesses the flattened data directly.
    if #args == 1 then
        local index = args[1]

        if type(index) ~= "number"
            or index % 1 ~= 0
            or index < 1
            or index > self:numel() then
            error("Index out of bounds.")
        end

        return self.data[index]
    end

    -- Multiple arguments are interpreted as multidimensional coordinates.
    return self.data[calculate_index(self.shape, args)]
end

-- Assigns a value using a flattened index or multidimensional coordinates.
-- This operation modifies the existing tensor.
function Tensor:set(...)
    local args = {...}

    if #args < 2 then
        error("Expected an index and a value.")
    end

    local value = args[#args]

    if type(value) ~= "number" then
        error("Tensor values must be numbers.")
    end

    local index

    -- A single index accesses the flattened data.
    if #args == 2 then
        index = args[1]

        if type(index) ~= "number"
            or index % 1 ~= 0
            or index < 1
            or index > self:numel() then
            error("Index out of bounds.")
        end
    else
        -- All arguments except the last represent coordinates.
        local indices = {}

        for i = 1, #args - 1 do
            indices[i] = args[i]
        end

        index = calculate_index(self.shape, indices)
    end

    self.data[index] = value

    return self
end

--[[ Transformations ]]--

-- Creates an independent copy of the tensor.
function Tensor:clone()
    return Tensor.new(
        copy_table(self.data),
        copy_table(self.shape)
    )
end

-- Changes the tensor's shape without changing its element count.
function Tensor:reshape(new_shape)
    validate_shape(new_shape)

    if shape_numel(new_shape) ~= self:numel() then
        error("Cannot reshape tensor: incompatible shape.")
    end

    return Tensor.new(self.data, new_shape)
end

-- Converts the tensor into a one-dimensional tensor.
function Tensor:flatten()
    return self:reshape({self:numel()})
end

-- Swaps the rows and columns of a two-dimensional tensor.
function Tensor:transpose()
    if self.ndim ~= 2 then
        error("Transpose currently supports 2D tensors only.")
    end

    local rows = self.shape[1]
    local columns = self.shape[2]
    local data = {}

    -- Read each column and append its values to the new flat table.
    for column = 1, columns do
        for row = 1, rows do
            data[#data + 1] = self:get(row, column)
        end
    end

    return Tensor.new(data, {columns, rows})
end

--[[ Reductions ]]--

-- Returns the sum of all tensor elements.
function Tensor:sum()
    local result = 0

    for _, value in ipairs(self.data) do
        result = result + value
    end

    return result
end

-- Returns the arithmetic mean of all tensor elements.
function Tensor:mean()
    return self:sum() / self:numel()
end

-- Returns the smallest element in the tensor.
function Tensor:min()
    local result = self.data[1]

    for _, value in ipairs(self.data) do
        if value < result then
            result = value
        end
    end

    return result
end

-- Returns the largest element in the tensor.
function Tensor:max()
    local result = self.data[1]

    for _, value in ipairs(self.data) do
        if value > result then
            result = value
        end
    end

    return result
end

--[[ Element-wise operations ]]--

-- Adds corresponding elements or adds a scalar to every element.
function Tensor:add(other)
    return apply_elementwise(self, other, function(a, b)
        return a + b
    end)
end

-- Subtracts corresponding elements or subtracts a scalar from every element.
function Tensor:sub(other)
    return apply_elementwise(self, other, function(a, b)
        return a - b
    end)
end

-- Multiplies corresponding elements or multiplies every element by a scalar.
function Tensor:mul(other)
    return apply_elementwise(self, other, function(a, b)
        return a * b
    end)
end

-- Divides corresponding elements or divides every element by a scalar.
function Tensor:div(other)
    return apply_elementwise(self, other, function(a, b)
        return a / b
    end)
end

-- Raises corresponding elements or every element to a scalar power.
function Tensor:pow(other)
    return apply_elementwise(self, other, function(a, b)
        return a ^ b
    end)
end

-- Returns a tensor containing the absolute value of each element.
function Tensor:abs()
    return apply_elementwise(self, 1, function(a)
        return math.abs(a)
    end)
end

-- Returns a tensor containing the square root of each element.
function Tensor:sqrt()
    return apply_elementwise(self, 1, function(a)
        return math.sqrt(a)
    end)
end

--[[ Element-wise comparisons ]]--

-- Compares corresponding elements for equality.
-- Returns 1 for true and 0 for false.
function Tensor:eq(other)
    return apply_elementwise(self, other, function(a, b)
        return a == b and 1 or 0
    end)
end

-- Compares corresponding elements using greater-than.
function Tensor:gt(other)
    return apply_elementwise(self, other, function(a, b)
        return a > b and 1 or 0
    end)
end

-- Compares corresponding elements using less-than.
function Tensor:lt(other)
    return apply_elementwise(self, other, function(a, b)
        return a < b and 1 or 0
    end)
end

--[[ Matrix operations ]]--

-- Performs matrix multiplication between two 2D tensors.
function Tensor:matmul(other)
    if self.ndim ~= 2 or other.ndim ~= 2 then
        error("Matrix multiplication requires 2D tensors.")
    end

    local rows = self.shape[1]
    local inner = self.shape[2]
    local other_rows = other.shape[1]
    local columns = other.shape[2]

    if inner ~= other_rows then
        error("Incompatible tensor shapes for matrix multiplication.")
    end

    local result = {}

    for i = 1, rows do
        for j = 1, columns do
            local sum = 0

            for k = 1, inner do
                sum = sum + self:get(i, k) * other:get(k, j)
            end

            result[#result + 1] = sum
        end
    end

    return Tensor.new(result, {rows, columns})
end

--[[ Lua arithmetic operators ]]--

-- Allows tensors to use native Lua arithmetic operators.
Tensor.__add = Tensor.add
Tensor.__sub = Tensor.sub
Tensor.__mul = Tensor.mul
Tensor.__div = Tensor.div
Tensor.__pow = Tensor.pow

-- Implements unary negation.
Tensor.__unm = function(self)
    return self:mul(-1)
end

return Tensor
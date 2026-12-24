function print_tensor(tensor)
    print("Data: { " .. table.concat(tensor.data, ", ") .. " }")
    print("Shape: { " .. table.concat(tensor.shape, ", ") .. " }")
    print("Number of dimensions: " .. tensor.ndim)
end

return {
    print_tensor = print_tensor
}
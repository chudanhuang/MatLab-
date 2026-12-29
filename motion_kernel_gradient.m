function update = motion_kernel_gradient(signal, residual, kernel_size)
    % 计算 conv2(signal, K, 'same') 的核更新方向，输入为观测值减预测值。
    % 每个通道独立做零填充互相关，再按核位置求和。只取中心所需的偏移。
    if ~isequal(size(signal), size(residual)) || ndims(signal) > 3
        error('motion:SizeMismatch', '信号与残差的尺寸必须一致。');
    end
    validateattributes(kernel_size, {'numeric'}, ...
        {'vector', 'numel', 2, 'positive', 'integer', 'finite'});
    if any(mod(kernel_size, 2) == 0)
        error('motion:EvenKernel', '模糊核的宽和高必须是奇数。');
    end
    ry = (kernel_size(1) - 1) / 2;
    rx = (kernel_size(2) - 1) / 2;
    height = size(signal, 1) + ry;
    width = size(signal, 2) + rx;
    rows = mod(-ry:ry, height) + 1;
    cols = mod(-rx:rx, width) + 1;
    update = zeros(kernel_size(1), kernel_size(2));
    for channel = 1:size(signal, 3)
        a = fft2(signal(:, :, channel), height, width);
        b = fft2(residual(:, :, channel), height, width);
        cross = real(ifft2(conj(a) .* b));
        update = update + cross(rows, cols);
    end
end

function tests = test_motion_kernel
    tests = functiontests(localfunctions);
end

function testGradientByFiniteDifferences(testCase)
    % 非对称核和不同的通道可检出翻转方向或跨通道累加错误。
    x = reshape(sin(1:144), [8, 6, 3]);
    target = reshape(cos(1:144), [8, 6, 3]);
    k = reshape(1:15, [3, 5]) / 120;
    residual = target - predict(x, k);
    actual = motion_kernel_gradient(x, residual, size(k));
    h = 1e-6;
    expected = zeros(size(k));
    for i = 1:numel(k)
        delta = zeros(size(k));
        delta(i) = h;
        plus = target - predict(x, k + delta);
        minus = target - predict(x, k - delta);
        expected(i) = (sum(minus(:).^2) - sum(plus(:).^2)) / (4 * h);
    end
    verifyEqual(testCase, actual, expected, 'AbsTol', 1e-7);
end

function y = predict(x, k)
    y = zeros(size(x));
    for i = 1:size(x, 3)
        y(:, :, i) = conv2(x(:, :, i), k, 'same');
    end
end

function testImpulseOffset(testCase)
    signal = zeros(9, 9);
    signal(5, 5) = 1;
    residual = zeros(9, 9);
    residual(4, 7) = 1;
    expected = zeros(15, 15);
    expected(7, 10) = 1;
    actual = motion_kernel_gradient(signal, residual, [15, 15]);
    verifyEqual(testCase, actual, expected, 'AbsTol', 1e-12);
end

function testRejectBadShape(testCase)
    f = @() motion_kernel_gradient(ones(5), ones(6), [3, 3]);
    verifyError(testCase, f, 'motion:SizeMismatch');
end

function testGrayscaleAndRgb(testCase)
    state = rng(7);
    cleanup = onCleanup(@() rng(state));
    path = [tempname, '.png'];
    remove = onCleanup(@() delete(path));
    for channels = [1, 3]
        image = uint8(randi(255, 32, 32, channels));
        imwrite(image, path);
        [restored, kernel] = dynamic_test(path, false);
        verifySize(testCase, restored, size(image));
        verifyTrue(testCase, all(isfinite(restored(:))));
        verifySize(testCase, kernel, [15, 15]);
        verifyGreaterThanOrEqual(testCase, min(kernel(:)), 0);
        verifyEqual(testCase, sum(kernel(:)), 1, 'AbsTol', 1e-10);
    end
end

clc
clear
% Compute fractional equation; the linear system is not solved directly.
% GMRES solves the M×M system.
% Convergence order depends on the regularity of the solution.
% The function hypergeom is slow in MATLAB. This comes from the expression of the source term and is independent of the discretization scheme.
% Therefore, the code runs slowly for small mesh sizes because many source-term evaluations involving hypergeom are required. This is not a deficiency of the method.


%% 1. Parameter settings
d = 2;
alpha = 1.8;  % choose alpha = 1.1, 1.6, 1.8
L = 2;        % choose L = 2

C_2alpha = 2^alpha / pi^(d/2) * gamma((d+alpha)/2) / gamma(-alpha/2);
v = 3; bb = v + alpha./2; % smoothness
u = @(x1,x2) (  (    1 - min(1,(x1.^2 + x2.^2))   ) .^bb   ) .* (x1.^2 + x2.^2 < 1);


%% 2. Load precomputed data for weight kernel ω_pq
% 1. Load PSI matrix (general)
load(sprintf('precomputed_PSI_L_%d.mat', L), sprintf('matrix_PSI_L_%d', L));

% 2. Load B matrix (automatically match alpha)
alpha_str = strrep(num2str(alpha), '.', '_');
load(sprintf('precomputed_matrix_B_L_%d_alpha_%s.mat', L, alpha_str), ...
sprintf('matrix_B_L_%d_alpha_%s', L, alpha_str));

% Integral values for singular part
integral1 = @(x) cos(x).^(alpha-2) - cos(x).^alpha; % integrand x^2y^2
integral2 = @(x) cos(x).^(alpha-2);                 % integrand x^2 or y^2
integral3 = @(x) cos(x).^alpha;                     % integrand x1
value1 = integral(integral1, 0,pi/4, 'RelTol', 1e-12, 'AbsTol', 1e-12);
value2 = integral(integral2, 0,pi/4, 'RelTol', 1e-12, 'AbsTol', 1e-12);
value3 = integral(integral3, 0,pi/4, 'RelTol', 1e-12, 'AbsTol', 1e-12);

%% Run for different mesh sizes
start_N = 2;
for i = 1:5

    startTime = tic;
    N = start_N^i; % Number of quadratic interpolation subintervals in half of one direction
    h = L/N;       % Mesh size for quadratic interpolation subintervals

    %% Domain of the solution (other domains are allowed only if analytic expressions are available there)
    % 2. Construct grid + circular mask
    grid_size = 4*N + 1;                    % Total discrete points, grid size (4N+1)×(4N+1)
    % Include midpoints of subintervals; spacing equals half the subinterval length (h/2)
    [x,y] = meshgrid( (-2*N:2*N)*(h/2) );  % (4N+1)×(4N+1) grid

    % The computational domain Ω is the unit disk
    mask = (x.^2 + y.^2) <= 1;         % 1 inside unit disk, 0 outside

    M = sum(mask(:));                  % Number of collocation points inside the disk
    idx = mask(:);                     % Indices of interior points in column-major order
    sigma = zeros(grid_size,grid_size);
    sigma(idx) = 1:M;                  % Mapping: grid index → vector index (1~M) for collocation points


    %% Call Get_A (pass pre-defined h/value1/2/3)
    omega = Get_A(L, h, alpha, value1, value2, value3, ...
    eval(sprintf('matrix_PSI_L_%d', L)), ...
    eval(sprintf('matrix_B_L_%d_alpha_%s', L, alpha_str)));

    C = sum(omega(:)); % Constant before the diagonal term
    omega(2*N+1,2*N+1) = omega(2*N+1,2*N+1) - C; % w00 = w00 - C

    t1time = tic; % Timer for evaluating the exact solution
    [U_real, f, Collocation_Point] = GetF1(C_2alpha,alpha,L,mask,grid_size,x,y,u, bb);

    time11111(i) = toc(t1time);
    fprintf('Iteration %d, mesh size: %f, exact-solution evaluation time %.4f\n', i, h, time11111(i));




    %% Given omega and f (only interior collocation points inside the disk), solve the equation
    % Inside the circular domain, solve the large system efficiently; all points outside the disk are set to zero.

    % 1. Precompute FFT
    npad = grid_size + grid_size - 1;
    Wpad = zeros(npad);
    Wpad(1:grid_size,1:grid_size) = omega;
    Wfft = fft2(Wpad); % FFT version of the kernel, reused repeatedly

    % 3. Right-hand side restricted to interior points (f is already this vector)
    f_M = f(:);   % f is the M-dimensional right-hand side

    % The equation reads: A * U = f
    % f is known
    % Only interior points are solved, so we take the interior part f_M

    % 4. Define the operator: input M-dimensional vector, output M-dimensional vector
    % Input: U defined on interior points; Output: A*U restricted to interior points
    Amat = @(u) Afun_vec(u, Wfft, C_2alpha, grid_size, npad, idx);

    % 5. GMRES for the M×M system (well-posed, stable) to solve A * U = f

    M = length(f_M);
    [U_M,flag,relres,iter] = gmres(Amat, f_M, [], 1e-8, M);

    r = abs(U_real - U_M);
    norm_inf(i) = norm(r, inf);

    time22222(i) = toc(startTime);
    fprintf('Iteration %d, mesh size: %f, linear-solve time %.4f\n', i, h, time22222(i));


    TIME(i) = time22222(i) - time11111(i);

end

format short e
Infinity_norm = norm_inf'

format short g
order = convergence(norm_inf)


% 2D FFT-based convolution for data inside the circle; exterior entries are forced to zero.
% This function is tailored for solving equations on circular domains.
function y = Afun_vec(u, Wfft, C2a, n, npad, idx)

% Restrict to interior points; exterior points are zero
u_full = zeros(n*n, 1);   % Flattened n×n zero array
u_full(idx) = u;          % Assign values only to interior points

u2 = reshape(u_full, n, n); % Recover full n×n grid with zero exterior

% FFT convolution
upad = zeros(npad);            % Larger zero array for zero padding
upad(1:n,1:n) = u2;            % Place n×n data at the top-left corner
ufft = fft2(upad);              % 2D FFT to frequency domain
convfft = Wfft .* ufft;         % Pointwise multiplication in frequency domain
conv2d = ifft2(convfft);        % Inverse FFT back to physical domain

% Extract the central n×n block from the padded npad×npad array
% real() removes tiny spurious imaginary noise introduced by FFT
s = (npad - n)/2 + 1;   % Starting index
e = s + n - 1;          % Ending index
res2d = real(conv2d(s:e,s:e));

y = C2a * res2d(:);
y = y(idx);  % Return only interior values
end

% Compute convergence order
function convergence_order = convergence(errorA)
convergence_order = zeros(length(errorA)-1, 1);
for i = 2:length(errorA)
p = log(errorA(i-1) / errorA(i)) / log(2);
convergence_order(i-1) = p;
end
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Core function: source term f (M-dimensional vector)
% For the solution u = @(x1,x2) ((1 - (x1.^2 + x2.^2)).^(alpha./2)) .* (x1.^2 + x2.^2 < 1);
function [U_real, F] = GetF(C_2alpha,alpha,L,mask,grid_size,x,y,u)

f_grid = zeros(grid_size);
real = 2^alpha * gamma(1 + alpha/2) .* gamma((2 + alpha)/2) / gamma(2/2); % source term
% Extract values at mask=1 in column-major order
f_grid(mask) = real;
f = f_grid(mask);
% Far-field term for compactly supported or exponentially decaying functions
farTerm = - u(x(mask),y(mask)) * 4* pi/alpha * L^(-alpha);
F = f  - C_2alpha/2 * farTerm;

U_real = u(x(mask),y(mask));
end

% For the solution max( (1 - (x1.^2 + x2.^2)) , 0 ).^(3 + alpha./2)
function [U_real, F, Collocation_Point] = GetF1(C_2alpha,alpha,L,mask,grid_size,x,y,u, bb)

f_grid = zeros(grid_size);
X = [x(mask)'; y(mask)']; % Compute |x|^2 (vectorized, works for arbitrary dimension)
real = frac_laplace_kernel(X, 2, alpha, bb, C_2alpha);% source term

f_grid(mask) = real;
f = f_grid(mask);
% Far-field term
farTerm = - u(x(mask),y(mask)) * 4* pi/alpha * L^(-alpha);
F = f  - C_2alpha/2 * farTerm;

U_real = u(x(mask),y(mask));
Collocation_Point = [x(mask),y(mask)];


end
% Evaluate the fractional Laplacian of the test function
function val = frac_laplace_kernel(x, d, alpha, p, c_d_alpha)

% 1. Compute |x|^2 (vectorized, arbitrary dimension; sum over rows)
r2 = sum(x.^2, 1);

% 2. Precompute constants (scalars, evaluated once)
pi_term = pi^(d/2);
gamma_term = gamma(d/2);
a1 = -alpha/2;
b1 = p+1;
beta_term = gamma(a1) .* gamma(b1) ./ gamma(a1+b1);

% 3. Parameters for hypergeometric function
a = (alpha + d)/2;
b = -p + alpha/2;
c = d/2;

% 4. Vectorized evaluation of hypergeom; MATLAB hypergeom accepts arrays
hyp2f1 = hypergeom([a, b], c, r2);  % {}_2F_1(a,b;c;z)

% 5. Combine all terms with broadcasting
val = c_d_alpha * (pi_term / gamma_term) * beta_term .* hyp2f1;
end

% Core function: source term f defined on the full grid (4N+1×4N+1)
% For ((1 - (x1.^2 + x2.^2)).^(alpha./2))
function F = GET_F(C_2alpha,alpha,L,x,y,u)

    real = 2^alpha * gamma(1 + alpha/2) .* gamma((2 + alpha)/2) / gamma(2/2);% source term
    farTerm = - u(x,y) * 4* pi/alpha * L^(-alpha);
    F = real  - C_2alpha/2 * farTerm;

end

% Assemble coefficient matrix W
function W = Get_A(L,h,alpha,value1,value2,value3,matrix_struct,matrix_B_L_2_alpha_0_5)

    h_str = strrep(num2str(h, 4), '.', '_');
    PSI_name = ['h_', h_str];
    B_name = ['B_h_', h_str];
    matrix_PSI = matrix_struct.(PSI_name);
    B_L_2_alpha_0_5 = matrix_B_L_2_alpha_0_5.(B_name);

    C = matrix_PSI .* B_L_2_alpha_0_5; % 6N×6N
    new_C = merge_cols(C); % 4N+1 × 4N+1

    W = Interpolation(L/h,L/h,h,new_C,alpha,value1,value2,value3); % 4N+1×4N+1 matrix with singular correction

end

% Build Kronecker product matrix and merge rows and columns to get 4N+1×4N+1 matrix
function final_mat = merge_cols(kron_result)

    % Column merging: indices 3,6,9,... add the next column and delete it
    % Row merging: indices 3,6,9,... add the next row and delete it
    % Column merge first, then row merge; order does not affect the final matrix

    cols = size(kron_result, 2);
    merge_cols = 3:3:cols;
    merge_cols = merge_cols(merge_cols + 1 <= cols);

    mat_after_col = kron_result;
    mat_after_col(:, merge_cols) = mat_after_col(:, merge_cols) + mat_after_col(:, merge_cols + 1);
    mat_after_col(:, merge_cols + 1) = [];

    rows = size(mat_after_col, 1);
    merge_rows = 3:3:rows;
    merge_rows = merge_rows(merge_rows + 1 <= rows);

    mat_after_row = mat_after_col;
    mat_after_row(merge_rows, :) = mat_after_row(merge_rows, :) + mat_after_row(merge_rows + 1, :);
    mat_after_row(merge_rows + 1, :) = [];

    final_mat = mat_after_row;
    
end

% Singular-part correction for the 4N+1×4N+1 matrix
function B = Interpolation(i,j,h,B,alpha,value1,value2,value3)

    s = 2*i-2  + 1;
    t = 2*j-2  + 1;

    result1 = 2*h^(-alpha)/(4-alpha) * value1;
    result2 = h^(-alpha)*(2/(2-alpha) - 4/(4-alpha)) * value2 +...
    4*h^(-alpha)/(4-alpha) * value3;
    result3 = 8*h^(4-alpha) * ( (1/(4-alpha) - 1/(2-alpha))* value2 + (1/(-alpha) - 1/(4-alpha))* value3);

    % First block column
    B(s,t) =  B(s,t) + result1;
    B(s+2,t) = B(s+2,t) + result2;
    B(s+4,t) = B(s+4,t)+ result1;

    % Second block column
    B(s,t+2) =B(s,t+2) + result2;
    B(s+2,t+2) =B(s+2,t+2) + result3;
    B(s+4,t+2) =B(s+4,t+2) + result2;


    B(s,t+4) =B(s,t+4) + result1;
    B(s+2,t+4) =B(s+2,t+4) + result2;
    B(s+4,t+4) =B(s+4,t+4) + result1;
    
end

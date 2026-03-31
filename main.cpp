#include <lumina/core/vector.hpp>
#include <lumina/core/matrix.hpp>
#include <lumina/linearalgebra/gaussian_elimination.hpp>
#include <lumina/linearalgebra/lu_decomposition.hpp>
#include <lumina/linearalgebra/iterative_solvers.hpp>
#include <lumina/ode/euler.hpp>
#include <lumina/ode/runge_kutta.hpp>
#include <iostream>

using namespace lumina::core;
using namespace lumina::linearalgebra;
using namespace lumina::ode;
using namespace std;

int task1() {
    // 1. Create two 3D double vectors:
    Vec3d u{1.0, 2.0, 3.0};
    Vec3d v{4.0, 5.0, 6.0};

    // 2. Compute and print the dot product of u and v.
    double dot_product = u.Dot(v);
    cout << dot_product << '\n';

    // 3. Compute and print the Euclidean norm of u.
    double norm = u.Norm();
    cout << norm << '\n';

    // 4. Normalise u and print the resulting unit vector.
    Vec3d normalised = u.Normalised();
    cout << normalised << '\n';

    // 5. Compute and print the cross product of u and v.
    Vec3d cross = u.Cross(v);
    cout << cross << '\n';
}

int task2() {
    // 1. Create the following 4x4 double matrix A:
    Matrix4d A{
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12},
        {13, 14, 15, 16}
    };

    // 2. Print the transpose of A.
    Matrix4d T = A.Transpose();
    cout << T.Prettify() << "\n\n";

    // 3. Create a 4x4 identity matrix B using Matrix4d::Identity()
    Matrix4d B = Matrix4d::Identity();
    cout << B.Prettify() << "\n\n";

    // and compute and print A + B.
    Matrix4d C = A + B;
    cout << C.Prettify() << "\n\n";

    // 4. Multiply A by the scalar 2.0 and print the result.
    Matrix4d D = A * 2.0;
    cout << D.Prettify() << "\n\n";

    // 5. Compute and print the Frobenius norm of A.
    double frobo = A.FrobeniusNorm();
    cout << frobo << "\n";
}

int task3() {
    // Use the following 4x4 system Ax = b:
    Matrix4d A{
        {4, 3, 2, 1},
        {3, 4, 3, 2},
        {2, 3, 4, 3},
        {1, 2, 3, 4}
    };

    Vec4d b{10, 12, 12, 10};

    // 1. Use GaussianSolve(A, b) to find the solution vector x
    Vec4d x = GaussianSolve(A, b);
    
    // 2. Print the solution vector x.
    cout << x << "\n\n";
    cout << "Solution\n";
    cout << A * x << '\n';
    
    // 3. Verify by computing A * x and checking it equals b.
    cout << "Actual\n";
    cout << b << '\n';

    cout << "Equals? " << ((A * x == b) ? "Yes" : "No") << '\n';
}

int task4() {
    // Using the same A and b as Task 3:
    Matrix4d A{
        {4, 3, 2, 1},
        {3, 4, 3, 2},
        {2, 3, 4, 3},
        {1, 2, 3, 4}
    };

    Vec4d b{10, 12, 12, 10};

    // 1. Compute the LU decomposition using LUDecompose(A).
    LUResult<double, 4> lu = LUDecompose(A);

    // 2. Print the resulting L and U matrices.
    cout << "Result for L: \n";
    cout << lu.L.Prettify() << '\n';

    cout << "Result for U: \n";
    cout << lu.U.Prettify() << '\n';

    // 3. Solve Ax = b using LUSolve(lu, b).
    Vec4d Ax = LUSolve(lu, b);

    // 4. Compute and print the determinant using LUDeterminant(lu).
    double det = LUDeterminant(lu);

    cout << "Determinant: \n";
    cout << det << '\n';

    // 5. Compare your solution to the result from Task 3.
    Vec4d s{1, 1, 1, 1};

    cout << "Equals? " << ((s == Ax) ? "Yes" : "No") << '\n';
}

int task5() {
    // Use the following 4x4 system Ax = b:
    Matrix4d A{
        {10, 1, 2, 1},
        {1, 10, 1, 2},
        {2, 1, 10, 1},
        {1, 2, 1, 10}
    };

    Vec4d b{14, 14, 14, 14};

    // 1. Solve Ax = b using: auto result = Jacobi(A, b);
    auto result_jacobi = Jacobi(A, b);

    // 2. Solve Ax = b using GaussSeidel(A, b).
    auto result_gs = GaussSeidel(A, b);

    // 3. For each solver, print:
    // result.x - the solution vector
    // result.iterations - number of iterations taken
    // result.residual - final residual

    cout << "Jacobi Result: \n";
    cout << result_jacobi.x << '\n';
    cout << result_jacobi.iterations << '\n';
    cout << result_jacobi.residual << '\n' << '\n';

    cout << "GaussSeidel Result: \n";
    cout << result_gs.x << '\n';
    cout << result_gs.iterations << '\n';
    cout << result_gs.residual << '\n';

    // 4. Which method converged faster?
    cout << (result_gs.iterations < result_jacobi.iterations ? "Gauss-Seidel" : "Jacobi") << " converged faster.\n";
}

int task6() {
    // Solve: y' = -y, y(0) = 1 over t = [0, 5]
    // Exact solution: y(t) = e^(-t), so y(5) = 0.0067379...
    // Define the ODE function as:
    ODEFunction f = [](double t, const State &y) -> State {
        return { -y[0] };
    };
    
    // For each, print the final value of y at t = 5
    // Which method is most accurate?
    // For RK45, also print steps_accepted and steps_rejected

    // 1. Solve using Euler(f, 0.0, 5.0, {1.0}, 0.1)
    auto euler_result = Euler(f, 0.0, 5.0, {1.0}, 0.1);
    cout << euler_result.y[euler_result.t.size() - 1][0] << '\n';

    // 2. Solve using RK4(f, 0.0, 5.0, {1.0}, 0.1)
    auto rk4_result = RK4(f, 0.0, 5.0, {1.0}, 0.1);
    cout << rk4_result.y[rk4_result.t.size() - 1][0] << '\n';

    // 3. Solve using RK45(f, 0.0, 5.0, {1.0})
    auto rk45_result = RK45(f, 0.0, 5.0, {1.0});
    cout << rk45_result.y[rk45_result.t.size() - 1][0] << '\n';

    cout << "Steps Accepted:\n" << rk45_result.steps_accepted << '\n';
    cout << "Steps Rejected:\n" << rk45_result.steps_rejected << '\n';
}
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using MathNet.Numerics;
using MathNet.Numerics.LinearAlgebra;

public class Kabsch : MonoBehaviour
{

    // The two objects to align
    public List<Vector3> targetCoordinates;
    public List<Vector3> sourceCoordinates;


    public List<Vector3> ApplyKabsch()
    {

        Debug.Log("Aligning shapes with Kabsch.");
        double[,] P = ConvertToArray(targetCoordinates);
        double[,] Q = ConvertToArray(sourceCoordinates);

        (double[,] cP, double[,] P_centered) = RemoveCentroid(P);
        (double[,] cQ, double[,] Q_centered) = RemoveCentroid(Q);

        double[,] H = CovarianceMatrix(P_centered, Q_centered);
        double[,] R = OptimalRotationMatrix(H);
        Vector3 t = TranslationVector(R, cP, cQ);

        List<Vector3> alignedPoints = AlignToTarget(sourceCoordinates, R, t);

        return alignedPoints;
    }


    private static (double[,], double[,]) RemoveCentroid(double[,] M)
    {
        // M: (N: nr.points, D: point dim.)
        // This currently works for D=3. 

        int N = M.GetLength(0);

        // 1) centroid (mean)
        double cx = 0, cy = 0, cz = 0;
        for (int i = 0; i < N; i++)
        {
            cx += M[i, 0];
            cy += M[i, 1];
            cz += M[i, 2];
            // c ....
        }
        cx /= N; cy /= N; cz /= N;

        // 2) subtract centroid from all points
        for (int i = 0; i < N; i++)
        {
            M[i, 0] -= cx;
            M[i, 1] -= cy;
            M[i, 2] -= cz;
            // M[i, ....]
        }

        double[,] centroid = new double[,]
        {
            { cx },
            { cy },
            { cz }
        };

        return (centroid, M); 
    }


    private static double[,] CovarianceMatrix(double[,] P, double[,] Q)
    {
        double[,] PT = Transpose(P);
        double[,] H = Multiply(PT, Q);
        return H;
    }



    private static double[,] OptimalRotationMatrix(double[,] H)
    {
        // Dimensionality
        int D = H.GetLength(0);
        
        (double[,] U, double[] S, double[,] VT) = SVD(H);

        var U_mat = Matrix<double>.Build.DenseOfArray(U);
        var VT_mat = Matrix<double>.Build.DenseOfArray(VT);

        // This prevents mirroring --> forces a natural rotation in space.
        double det = (U_mat * VT_mat).Determinant();
        double d = det < 0.0 ? -1.0 : 1.0; // sign of determinant

        double[,] M = Matrix<double>.Build.DenseDiagonal(D, D, i =>
        {
            if (i == 0) return 1.0;
            if (i == 1) return 1.0;
            return d;

        }).ToArray();


        double[,] R = Multiply(Multiply(U, M), VT);

        return R;
    }

    private static Vector3 TranslationVector(double[,] R, double[,] cP, double[,] cQ)
    {
        return ColToVec3(cP) - ColToVec3(Multiply(R, cQ));
    }

    private static List<Vector3> AlignToTarget(List<Vector3> sourcePoints, double[,] R, Vector3 t)
    {

        List<Vector3> aligned = new List<Vector3>(sourcePoints.Count);

        for (int i = 0; i < sourcePoints.Count; i++)
        {
            // R * q + t
            double[,] q = Vec3ToCol(sourcePoints[i]);         // 3x1
            double[,] Rq = Multiply(R, q);                    // 3x1

            Vector3 qAligned = ColToVec3(Rq) + t;
            aligned.Add(qAligned);
        }

        return aligned;
    }

    private static double[,] ConvertToArray(List<Vector3> points)
    {

        int n = points.Count;
        var m = new double[n, 3];

        for (int i = 0; i < n; i++)
        {
            var v = points[i];
            m[i, 0] = v.x;
            m[i, 1] = v.y;
            m[i, 2] = v.z;
        }

        return m;
    }

    private static double[,] Multiply(double[,] A, double[,] B)
    {
        // A : (N: nr. points, D: point dim.)
        // B : (N: nr. points, D: point dim.)

        int rA = A.GetLength(0);
        int cA = A.GetLength(1);
        int rB = B.GetLength(0);
        int cB = B.GetLength(1);

        if (cA != rB) throw new System.ArgumentException("Incompatible matrix sizes");

        var C = new double[rA, cB];

        for (int i = 0; i < rA; i++)
            for (int j = 0; j < cB; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < cA; k++)
                    sum += A[i, k] * B[k, j];
                C[i, j] = sum;
            }

        return C;
    }



    private static double[,] Transpose(double[,] M)
    {

        int rows = M.GetLength(0);
        int cols = M.GetLength(1);

        var result = new double[cols, rows];

        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                result[c, r] = M[r, c];

        return result;
    }

    
    public static (double[,] U, double[] S, double[,] VT) SVD(double[,] H)
    {
        // Optional but often safer in Unity builds:
        Control.UseManaged(); 

        var H_mat = Matrix<double>.Build.DenseOfArray(H);

        var svd = H_mat.Svd();               
        var U = svd.U.ToArray();
        var S = svd.S.ToArray();        
        var VT = svd.VT.ToArray();

        return (U, S, VT);
    }


    private static Vector3 ColToVec3(double[,] c)
    {
        // expects 3x1
        return new Vector3(
            (float)c[0, 0],
            (float)c[1, 0],
            (float)c[2, 0]
        );
    }

    private static double[,] Vec3ToCol(Vector3 v)
    {
        // expects 3x1
        return new double[,]
        {
        { v.x },
        { v.y },
        { v.z }
        };
    }



    /// Example implementation:
    /// Kabsch kabsch = new Kabsch();
    /// kabsch.targetCoordinates = targetCoordinates;
    /// kabsch.sourceCoordinates = sourceCoordinates;
    /// List<Vector3> sourceAligned = kabsch.ApplyKabsch();
    /// To verify, apply the sourceAligned coordinates to 
    /// the old sourceObject coordinates.

}

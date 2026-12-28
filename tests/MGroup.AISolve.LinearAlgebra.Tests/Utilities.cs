using System;
using System.Collections.Generic;

namespace MGroup.AISolve.LinearAlgebra.Tests
{
	/// <summary>
	/// Utility methods to check equality.
	/// </summary>
	public static class Utilities
	{
		/// <summary>
		/// Checks if two lists of 1st order tensors have equal entries.
		/// </summary>
		/// <param name="tensors1">The first list of tensors to check.</param>
		/// <param name="tensors2">The second list of tensors to check.</param>
		/// <param name="tolerance">
		/// Two values are equal if the absolute of their relative difference is less than this tolerance.
		/// </param>
		/// <returns>True if the tensors are equal. False, otherwise.</returns>
		public static bool AreTensorsEqual(IReadOnlyList<double[]> tensors1, IReadOnlyList<double[]> tensors2, double tolerance)
		{
			if (tensors1.Count != tensors2.Count) return false;
			for (int i = 0; i < tensors1.Count; ++i)
			{
				if (tensors1[i].Length != tensors2[i].Length) return false;
				for (int j = 0; j < tensors1[i].Length; ++j)
				{
					if (!AreValuesEqual(tensors1[i][j], tensors2[i][j], tolerance)) return false;
				}
			}
			return true;
		}

		/// <summary>
		/// Checks if two scalar values are equal.
		/// </summary>
		/// <param name="value1">The first value to check.</param>
		/// <param name="value2">The second value to check.</param>
		/// <param name="tolerance">
		/// Two values are equal if the absolute of their relative difference is less than this tolerance.
		/// </param>
		/// <returns>True if the tensors are equal. False, otherwise.</returns>
		public static bool AreValuesEqual(double value1, double value2, double tolerance)
		{
			if (Math.Abs(value2) <= tolerance) // Can't divide with expected ~= 0. 
			{
				if (Math.Abs(value1) <= tolerance) return true;
				else return false;
			}
			else return (Math.Abs(1.0 - value1 / value2) < tolerance) ? true : false;
		}
	}
}

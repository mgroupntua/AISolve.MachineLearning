using MGroup.AISolve.Core;
using MGroup.LinearAlgebra.Iterative.Stationary.CSR;
using MGroup.LinearAlgebra.Matrices;
using MGroup.LinearAlgebra.Vectors;
using MGroup.MachineLearning.TensorFlow;
using MGroup.MachineLearning.Utilities;

using System;
using System.Collections.Generic;

namespace MGroup.AISolve.MachineLearning.Pod2G
{
	/// <summary>
	/// Implements the <see href="https://arxiv.org/abs/2207.02543">POD2G algorithm</see> with a CAE-FFNN surrogate for the 
	/// solution of parameterized linear steady state computational mechanics problems.
	/// </summary>
	public abstract class Pod2GResponse : IModelResponse, IAIResponse
	{
		protected IList<double[]> trainingModelParameters = new List<double[]>();
		protected IList<Vector> trainingSolutionVectors = new List<Vector>();
		protected Pod2GPreconditioner pod2gPreconditioner;

		/// <summary>
		/// The number of components that the set of raw solutions will be decomposed when POD is applied.
		/// </summary>
		public int PodPrincipalComponents { get; }

		/// <summary>
		/// The <see cref="CaeFffnSurrogate"/> that will be used to accelerate the POD-2G algorithm.
		/// </summary>
		public CaeFffnSurrogate CaeFffnSurrogate { get; }

		/// <summary>
		/// Constructs a <see cref="Pod2GResponse"/> object that implements the
		/// <see href="https://arxiv.org/abs/2207.02543">POD2G algorithm</see> for the solution of 
		/// parameterized linear steady state computational mechanics problems.
		/// </summary>
		/// <param name="podPrincipalComponents">The number of components that the set of raw solutions will be decomposed when POD is applied.</param>
		public Pod2GResponse(int podPrincipalComponents)
		{
			var datasetSplitter = new DatasetSplitter()
			{
				MinTestSetPercentage = 0.2,
				MinValidationSetPercentage = 0,
			};
			datasetSplitter.SetOrderToContiguous(DataSubsetType.Training, DataSubsetType.Test);

			var surrogateBuilder = new CaeFffnSurrogate.Builder()
			{
				CaeBatchSize = 20,
				CaeLearningRate = 0.001f,
				CaeNumEpochs = 50, //paper used 500
				DecoderFiltersWithoutOutput = new int[] { 64, 128, 256 },
				EncoderFilters = new int[] { 256, 128, 64, 32 },
				FfnnBatchSize = 20,
				FfnnHiddenLayerSize = 64,
				FfnnLearningRate = 0.0001f,
				FfnnNumEpochs = 300, // paper used 3000
				FfnnNumHiddenLayers = 6,
				Splitter = datasetSplitter,
			};

			PodPrincipalComponents = podPrincipalComponents;
			CaeFffnSurrogate = surrogateBuilder.BuildSurrogate();
			var smoothing = new MultigridLevelSmoothing();
			smoothing.AddPreSmoother(new GaussSeidelIterationCsr(forwardDirection: true), numApplications: 1);
			smoothing.AddPreSmoother(new GaussSeidelIterationCsr(forwardDirection: false), numApplications: 1); //TODO: Only use 1 symmetric GS
			smoothing.SetPostSmoothersSameAsPreSmoothers();
			pod2gPreconditioner = new Pod2GPreconditioner(keepOnlyNonZeroPrincipalComponents: true, smoothing, numIterations: 1);
		}

		/// <inheritdoc/>
		double[] IModelResponse.GetModelResponse(double[] parameterValues) => GetModelResponse(parameterValues, false);

		/// <inheritdoc/>
		double[] IAIResponse.GetModelResponse(double[] parameterValues) => GetModelResponse(parameterValues, true);

		/// <summary>
		/// Obtains the physical model's reponse by solving the linear system using an iterative method.
		/// </summary>
		/// <param name="parameterValues">An array with specific values of the physical model's parameters.</param>
		/// <param name="useAmgPreconditioner">
		/// If true, the POD-2G preconditioner will be used. If false, a standard preconditioner will be used instead.
		/// </param>
		/// <returns>The physical model's reponse.</returns>
		public abstract double[] GetModelResponse(double[] parameterValues, bool useAmgPreconditioner);

		/// <summary>
		/// Stores the <paramref name="response"/> of a model having the specific <paramref name="parameterValues"/>.
		/// This information will be used when <see cref="TrainWithRegisteredModelResponses"/> is called by <see cref="AISolver"/>.
		/// </summary>
		/// <param name="parameterValues">A double array containing arbitrary parameters ordered as in <see cref="IModelResponse.GetModelResponse"/>.</param>
		/// <param name="response">A double array with the raw values of the solution of the linear system.</param>
		public void RegisterModelResponse(double[] parameterValues, double[] response)
        {
            trainingModelParameters.Add(parameterValues);
            trainingSolutionVectors.Add(Vector.CreateFromArray(response));
        }

        /// <summary>
        /// Performs POD on the solution vectors and trains a <see cref="CaeFffnSurrogate"/> using the data
        /// obtained from <see cref="RegisterModelResponse"/>.
        /// </summary>
        public void TrainWithRegisteredModelResponses()
        {
            // Gather all previous solution vectors as columns of a matrix
            var numSamples = trainingSolutionVectors.Count;
            var numDofs = trainingSolutionVectors[0].Length;
            var solutionVectors = Matrix.CreateZero(numDofs, numSamples);
            for (var j = 0; j < numSamples; ++j)
            {
                solutionVectors.SetSubcolumn(j, trainingSolutionVectors[j]);
            }

            // Free up some memory by deleting the stored solution vectors
            trainingSolutionVectors.Clear();

            // AMG-POD training
            pod2gPreconditioner.Initialize(solutionVectors, PodPrincipalComponents);

            // Gather all previous model parameters
            if (trainingModelParameters.Count != numSamples)
            {
                throw new Exception($"Have gathered {trainingModelParameters.Count} sets of model parameters, " +
                    $"but {numSamples} solution vectors, while using initial preconditioner.");
            }

            var numParameters = trainingModelParameters[0].Length;
            var parametersAsArray = new double[numSamples, numParameters];
            for (var i = 0; i < numSamples; ++i)
            {
                if (trainingModelParameters[i].Length != numParameters)
                {
                    throw new Exception("The model parameter sets do not all have the same size");
                }

                for (var j = 0; j < numParameters; ++j)
                {
                    parametersAsArray[i, j] = trainingModelParameters[i][j];
                }
            }

            // CAE-FFNN training. Dimension 0 must be the number of samples.
            var solutionsAsArray = solutionVectors.Transpose().CopyToArray2D();
            CaeFffnSurrogate.TrainAndEvaluate(parametersAsArray, solutionsAsArray, null);
        }
	}
}

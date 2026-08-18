using System;
using System.Collections.Generic;

namespace BrainSim.Engine
{
    public class WorldModel
    {
        private readonly int _inputSize = 65; // 61 state + 4 action (one-hot)
        private readonly int _hiddenSize = 128;
        private readonly int _outputSize = 62; // 61 next state + 1 reward

        private double[,] _w1;
        private double[] _b1;
        private double[,] _w2;
        private double[] _b2;

        public double LearningRate { get; set; } = 0.0005; // Снижено для стабильности 62 выходов
        public double LastLoss { get; private set; }

        private readonly Random _random;

        public WorldModel()
        {
            _random = new Random(123);
            InitWeights();
        }

        private void InitWeights()
        {
            _w1 = HeInit(_inputSize, _hiddenSize);
            _b1 = new double[_hiddenSize];
            _w2 = HeInit(_hiddenSize, _outputSize);
            _b2 = new double[_outputSize];
        }

        private double[,] HeInit(int nIn, int nOut)
        {
            var w = new double[nIn, nOut];
            double std = Math.Sqrt(2.0 / nIn);
            for (int i = 0; i < nIn; i++)
                for (int j = 0; j < nOut; j++)
                    w[i, j] = NextGaussian(0, std);
            return w;
        }

        private double NextGaussian(double mean, double std)
        {
            double u1 = 1.0 - _random.NextDouble();
            double u2 = 1.0 - _random.NextDouble();
            double z = Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
            return mean + std * z;
        }

        private double[] PrepareInput(double[] state, int action)
        {
            var input = new double[_inputSize];
            Array.Copy(state, input, state.Length);
            input[61 + action] = 1.0; // One-hot кодирование действия
            return input;
        }

        // Метод для будущего "планирования в уме"
        public double[] Imagine(double[] state, int action)
        {
            if (state == null || state.Length != 61 || action < 0 || action > 3)
                return new double[_outputSize];

            var input = PrepareInput(state, action);
            return Forward(input);
        }

        private double[] Forward(double[] input)
        {
            var a1 = new double[_hiddenSize];
            for (int j = 0; j < _hiddenSize; j++)
            {
                double sum = _b1[j];
                for (int i = 0; i < _inputSize; i++)
                    sum += input[i] * _w1[i, j];
                a1[j] = Math.Max(0, sum); // ReLU
            }

            var output = new double[_outputSize];
            for (int j = 0; j < _outputSize; j++)
            {
                double sum = _b2[j];
                for (int i = 0; i < _hiddenSize; i++)
                    sum += a1[i] * _w2[i, j];
                output[j] = sum; // Linear для MSE
            }
            return output;
        }

        public double TrainBatch(List<Experience> batch)
        {
            if (batch.Count == 0) return 0;

            var dW1 = new double[_inputSize, _hiddenSize];
            var db1 = new double[_hiddenSize];
            var dW2 = new double[_hiddenSize, _outputSize];
            var db2 = new double[_outputSize];

            double totalLoss = 0;
            int processed = 0;

            foreach (var exp in batch)
            {
                if (exp.Done || exp.Sight.Length != 61 || exp.NextSight.Length != 61) continue;

                var input = PrepareInput(exp.Sight, exp.Action);

                var z1 = new double[_hiddenSize];
                var a1 = new double[_hiddenSize];
                for (int j = 0; j < _hiddenSize; j++)
                {
                    double sum = _b1[j];
                    for (int i = 0; i < _inputSize; i++)
                        sum += input[i] * _w1[i, j];
                    z1[j] = sum;
                    a1[j] = Math.Max(0, sum);
                }

                var output = new double[_outputSize];
                for (int j = 0; j < _outputSize; j++)
                {
                    double sum = _b2[j];
                    for (int i = 0; i < _hiddenSize; i++)
                        sum += a1[i] * _w2[i, j];
                    output[j] = sum;
                }

                var dz2 = new double[_outputSize];
                double sampleLoss = 0;

                // Ошибка предсказания следующего состояния (с клиппингом)
                for (int i = 0; i < 61; i++)
                {
                    double error = output[i] - exp.NextSight[i];
                    error = Math.Max(-2.0, Math.Min(2.0, error)); // Защита от взрыва градиентов
                    dz2[i] = error; // Накапливаем без деления
                    sampleLoss += error * error;
                }

                // Ошибка предсказания награды (с клиппингом)
                double rError = output[61] - exp.Reward;
                rError = Math.Max(-10.0, Math.Min(10.0, rError)); // Награды бывают до +/- 20
                dz2[61] = rError;
                sampleLoss += rError * rError;

                totalLoss += sampleLoss / _outputSize;
                processed++;

                // Backpropagation
                for (int i = 0; i < _hiddenSize; i++)
                    for (int j = 0; j < _outputSize; j++)
                        dW2[i, j] += a1[i] * dz2[j];

                for (int j = 0; j < _outputSize; j++)
                    db2[j] += dz2[j];

                var da1 = new double[_hiddenSize];
                for (int i = 0; i < _hiddenSize; i++)
                    for (int j = 0; j < _outputSize; j++)
                        da1[i] += dz2[j] * _w2[i, j];

                var dz1 = new double[_hiddenSize];
                for (int i = 0; i < _hiddenSize; i++)
                    dz1[i] = z1[i] > 0 ? da1[i] : 0;

                for (int i = 0; i < _inputSize; i++)
                    for (int j = 0; j < _hiddenSize; j++)
                        dW1[i, j] += input[i] * dz1[j];

                for (int j = 0; j < _hiddenSize; j++)
                    db1[j] += dz1[j];
            }

            if (processed > 0)
            {
                double scale = 1.0 / processed; // Усредняем по реально обработанным сэмплам

                // Защита: если Loss аномально огромный, пропускаем обновление весов
                if ((totalLoss / processed) > 100.0)
                {
                    LastLoss = totalLoss / processed;
                    return LastLoss;
                }

                for (int i = 0; i < _inputSize; i++)
                    for (int j = 0; j < _hiddenSize; j++)
                        _w1[i, j] -= LearningRate * dW1[i, j] * scale;
                for (int j = 0; j < _hiddenSize; j++)
                    _b1[j] -= LearningRate * db1[j] * scale;
                for (int i = 0; i < _hiddenSize; i++)
                    for (int j = 0; j < _outputSize; j++)
                        _w2[i, j] -= LearningRate * dW2[i, j] * scale;
                for (int j = 0; j < _outputSize; j++)
                    _b2[j] -= LearningRate * db2[j] * scale;
            }

            LastLoss = processed > 0 ? totalLoss / processed : 0;
            return LastLoss;
        }
    }
}
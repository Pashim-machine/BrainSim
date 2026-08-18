using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace BrainSim.Engine
{
    public class NeuralBrain
    {
        private readonly int _inputSize = 61;
        private readonly int _hiddenSize = 128;
        private readonly int _outputSize = 4;

        private double[,] _w1;
        private double[] _b1;
        private double[,] _w2;
        private double[] _b2;

        private double[,] _targetW1, _targetW2;
        private double[] _targetB1, _targetB2;

        public double LearningRate { get; set; } = 0.0015; // v13: стартовый заряд для 61 входа
        public double DiscountFactor { get; set; } = 0.95;
        public double ExplorationRate { get; set; } = 1.0;
        public double ExplorationDecay { get; set; } = 0.9995;
        public double MinExploration { get; set; } = 0.08;
        public int TargetUpdateFreq { get; set; } = 15000;
        public double LearningRateDecay { get; set; } = 0.99998;

        private readonly ReplayBuffer _buffer;
        private readonly Random _random;
        private int _updateCount = 0;
        private double _lastLoss = 0;

        public int InputSize => _inputSize;
        public int LastBatchProcessed { get; private set; } = 0;
        public double LastLoss => _lastLoss;
        public int ExperienceCount => _buffer.Size;

        private readonly WorldModel _worldModel;
        public double WorldModelLoss => _worldModel?.LastLoss ?? 0;

        public NeuralBrain(int bufferSize = 10000)
        {
            _random = new Random(42);
            _buffer = new ReplayBuffer(bufferSize);
            _worldModel = new WorldModel();
            InitWeights();
            Debug.WriteLine($"[BRAIN] Инициализирован: input={_inputSize}, hidden={_hiddenSize}, output={_outputSize}");
        }

        public void ClearBuffer() => _buffer.Clear();

        private void InitWeights()
        {
            _w1 = HeInit(_inputSize, _hiddenSize);
            _b1 = new double[_hiddenSize];
            _w2 = HeInit(_hiddenSize, _outputSize);
            _b2 = new double[_outputSize];
            CopyToTarget();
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

        public double[] Forward(double[] input, bool useTarget = false)
        {
            if (input == null || input.Length != _inputSize)
                return new double[_outputSize];

            var w1 = useTarget ? _targetW1 : _w1;
            var b1 = useTarget ? _targetB1 : _b1;
            var w2 = useTarget ? _targetW2 : _w2;
            var b2 = useTarget ? _targetB2 : _b2;

            var a1 = new double[_hiddenSize];
            for (int j = 0; j < _hiddenSize; j++)
            {
                double sum = b1[j];
                for (int i = 0; i < _inputSize; i++)
                    sum += input[i] * w1[i, j];
                a1[j] = Math.Max(0, sum);
            }

            var output = new double[_outputSize];
            for (int j = 0; j < _outputSize; j++)
            {
                double sum = b2[j];
                for (int i = 0; i < _hiddenSize; i++)
                    sum += a1[i] * w2[i, j];
                output[j] = sum;
            }

            return output;
        }

        public int Think(double[] sight)
        {
            if (sight == null || sight.Length != _inputSize)
                return _random.Next(0, _outputSize);

            if (_random.NextDouble() < ExplorationRate)
                return _random.Next(0, _outputSize);

            var qValues = Forward(sight);
            int bestAction = 0;
            for (int i = 1; i < _outputSize; i++)
                if (qValues[i] > qValues[bestAction])
                    bestAction = i;
            return bestAction;
        }

        public void Remember(double[] sight, int action, double reward, double[] nextSight, bool done)
        {
            _buffer.Add(sight, action, reward, nextSight, done);
        }

        public double Train(int updates = 4, int batchSize = 32)
        {
            double loss = 0;
            for (int i = 0; i < updates; i++)
                loss = Learn(batchSize);
            return loss;
        }

        public double Learn(int batchSize = 32)
        {
            if (_buffer.Size < batchSize)
            {
                _lastLoss = 0;
                LastBatchProcessed = 0;
                return 0;
            }

            var batch = _buffer.Sample(batchSize);

            // 🧠 Тренируем Модель Мира на том же батче!
            _worldModel.TrainBatch(batch);

            var dW1 = new double[_inputSize, _hiddenSize];
            var db1 = new double[_hiddenSize];
            var dW2 = new double[_hiddenSize, _outputSize];
            var db2 = new double[_outputSize];

            double totalLoss = 0;
            int processed = 0;

            foreach (var exp in batch)
            {
                if (exp.Sight.Length != _inputSize || exp.NextSight.Length != _inputSize)
                    continue;

                ForwardWithCache(exp.Sight, out double[] z1, out double[] a1, out double[] qValues);

                double targetQ;
                if (exp.Done)
                {
                    targetQ = exp.Reward;
                }
                else
                {
                    double[] onlineNextQ = Forward(exp.NextSight, useTarget: false);
                    int bestAction = 0;
                    for (int i = 1; i < onlineNextQ.Length; i++)
                        if (onlineNextQ[i] > onlineNextQ[bestAction])
                            bestAction = i;

                    double[] targetNextQ = Forward(exp.NextSight, useTarget: true);
                    targetQ = exp.Reward + DiscountFactor * targetNextQ[bestAction];
                }

                double error = qValues[exp.Action] - targetQ;
                error = Math.Max(-15.0, Math.Min(15.0, error)); // Расширяем клиппинг под новые награды
                totalLoss += error * error;
                processed++;

                var dz2 = new double[_outputSize];
                dz2[exp.Action] = error / processed;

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
                        dW1[i, j] += exp.Sight[i] * dz1[j];
                for (int j = 0; j < _hiddenSize; j++)
                    db1[j] += dz1[j];
            }

            LastBatchProcessed = processed;

            if (processed > 0)
            {
                double scale = (double)batchSize / processed;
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

            _updateCount++;
            if (_updateCount % TargetUpdateFreq == 0)
                CopyToTarget();

            _lastLoss = processed > 0 ? totalLoss / processed : 0;

            // v12: Стабильный плавный Decay (возврат к успешной логике v10)
            LearningRate *= LearningRateDecay;
            if (LearningRate < 0.0005) LearningRate = 0.0005;

            return _lastLoss;
        }

        private void ForwardWithCache(double[] input,
            out double[] z1, out double[] a1, out double[] output)
        {
            z1 = new double[_hiddenSize];
            a1 = new double[_hiddenSize];
            for (int j = 0; j < _hiddenSize; j++)
            {
                double sum = _b1[j];
                for (int i = 0; i < _inputSize; i++)
                    sum += input[i] * _w1[i, j];
                z1[j] = sum;
                a1[j] = Math.Max(0, sum);
            }

            output = new double[_outputSize];
            for (int j = 0; j < _outputSize; j++)
            {
                double sum = _b2[j];
                for (int i = 0; i < _hiddenSize; i++)
                    sum += a1[i] * _w2[i, j];
                output[j] = sum;
            }
        }

        private void CopyToTarget()
        {
            _targetW1 = (double[,])_w1.Clone();
            _targetB1 = (double[])_b1.Clone();
            _targetW2 = (double[,])_w2.Clone();
            _targetB2 = (double[])_b2.Clone();
        }

        public void DecayExploration()
        {
            ExplorationRate = Math.Max(MinExploration, ExplorationRate * ExplorationDecay);
        }

        public double[] PredictQValues(double[] state)
        {
            if (state == null || state.Length != _inputSize)
                return new double[_outputSize];

            return Forward(state); // Вызываем твой существующий метод прямого прохода сети
        }

        public int GetSmartAction(double[] state, double epsilon)
        {
            if (state == null || state.Length != _inputSize)
                return _random.Next(4);

            // Epsilon-greedy exploration
            if (_random.NextDouble() < epsilon)
                return _random.Next(4);

            // 🧠 МЕТАПОЗНАНИЕ: Если Воображение сломано (NaN), не обучилось (0) или галлюцинирует (>0.5)
            if (double.IsNaN(WorldModelLoss) || WorldModelLoss < 0.0001 || WorldModelLoss > 0.5)
            {
                double[] qValues = PredictQValues(state);
                int bestAction = 0;
                for (int i = 1; i < qValues.Length; i++)
                {
                    if (!double.IsNaN(qValues[i]) && qValues[i] > qValues[bestAction])
                        bestAction = i;
                }
                return bestAction;
            }

            // 🔮 ПРОВИДЕНИЕ (Foresight)
            int bestActionForesight = 0;
            double bestValue = double.NegativeInfinity;

            for (int a = 0; a < 4; a++)
            {
                double[] imagination = _worldModel.Imagine(state, a);

                if (imagination == null || imagination.Length < 62)
                    continue;

                double[] imaginedNextState = new double[61];
                Array.Copy(imagination, imaginedNextState, 61);
                double imaginedReward = imagination[61];

                // Защита от "сломанных галлюцинаций" (NaN и Infinity)
                if (double.IsNaN(imaginedReward) || double.IsInfinity(imaginedReward)) continue;
                if (Math.Abs(imaginedReward) > 50.0) continue; // Отсекаем аномальные выбросы

                // Оцениваем это воображаемое будущее с помощью Q-сети
                double[] nextQ = PredictQValues(imaginedNextState);
                double maxNextQ = double.NegativeInfinity;
                for (int i = 0; i < nextQ.Length; i++)
                {
                    if (!double.IsNaN(nextQ[i]) && !double.IsInfinity(nextQ[i]) && nextQ[i] > maxNextQ)
                        maxNextQ = nextQ[i];
                }
                if (double.IsInfinity(maxNextQ) || double.IsNaN(maxNextQ)) continue;

                double expectedValue = imaginedReward + (DiscountFactor * maxNextQ);

                if (expectedValue > bestValue)
                {
                    bestValue = expectedValue;
                    bestActionForesight = a;
                }
            }

            return bestActionForesight;
        }
    }
}
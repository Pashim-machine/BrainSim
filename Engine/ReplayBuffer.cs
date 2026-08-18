// Engine/ReplayBuffer.cs
using System;
using System.Collections.Generic;

namespace BrainSim.Engine
{
    public class ReplayBuffer
    {
        private readonly int _capacity;
        private readonly List<Experience> _buffer = new();
        private readonly Random _random = new();

        public int Size => _buffer.Count;

        public ReplayBuffer(int capacity)
        {
            _capacity = capacity;
        }

        public void Add(double[] sight, int action, double reward, double[] nextSight, bool done)
        {
            if (_buffer.Count >= _capacity)
                _buffer.RemoveAt(0);
            _buffer.Add(new Experience
            {
                Sight = (double[])sight.Clone(),
                Action = action,
                Reward = reward,
                NextSight = (double[])nextSight.Clone(),
                Done = done
            });
        }

        /// <summary>
        /// v11: recency-biased sampling.
        /// Чётные индексы — свежий опыт (последние 1000), нечётные — равномерный.
        /// </summary>
        public List<Experience> Sample(int batchSize)
        {
            var samples = new List<Experience>(batchSize);
            int recentWindow = Math.Min(1000, _buffer.Count);

            for (int i = 0; i < batchSize; i++)
            {
                int idx;
                if (i % 2 == 0 && recentWindow > 0)
                    idx = _buffer.Count - 1 - _random.Next(recentWindow);
                else
                    idx = _random.Next(_buffer.Count);
                samples.Add(_buffer[idx]);
            }
            return samples;
        }

        /// <summary>
        /// v11: Очистка буфера (например, при смене архитектуры мозга)
        /// </summary>
        public void Clear()
        {
            _buffer.Clear();
        }
    }

    public class Experience
    {
        public double[] Sight { get; set; } = Array.Empty<double>();
        public int Action { get; set; }
        public double Reward { get; set; }
        public double[] NextSight { get; set; } = Array.Empty<double>();
        public bool Done { get; set; }
    }
}
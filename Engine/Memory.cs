// Engine/Memory.cs
using System.Collections.Generic;

namespace BrainSim.Engine
{
    public class Memory
    {
        private readonly Queue<int> _recentActions = new();
        private readonly int _capacity;

        public Memory(int capacity = 5)
        {
            _capacity = capacity;
        }

        public IEnumerable<int> RecentActions => _recentActions;

        public void Remember(int action)
        {
            _recentActions.Enqueue(action);
            if (_recentActions.Count > _capacity)
                _recentActions.Dequeue();
        }

        public bool IsStuck()
        {
            if (_recentActions.Count < 4) return false;

            var arr = _recentActions.ToArray();
            int last = arr[arr.Length - 1];

            for (int i = arr.Length - 4; i < arr.Length; i++)
                if (arr[i] != last) return false;

            return true;
        }

        public void Clear() => _recentActions.Clear();
    }
}
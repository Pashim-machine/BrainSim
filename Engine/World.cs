// Engine/World.cs
using System;
using System.Collections.Generic;

namespace BrainSim.Engine
{
    public class World
    {
        public int Width { get; } = 20;
        public int Height { get; } = 20;
        public HashSet<(int X, int Y)> Walls { get; } = new();
        public HashSet<(int X, int Y)> Food { get; } = new();
        public HashSet<(int X, int Y)> Visited { get; } = new();

        public int AgentX { get; set; }
        public int AgentY { get; set; }
        public int Score { get; set; }
        public int Energy { get; private set; } = 100;
        public bool IsDead { get; private set; }
        public int Deaths { get; private set; }
        public int Episode { get; private set; } = 1;

        private readonly Random _random = new();

        public World() { NewEpisode(); }

        public void NewEpisode()
        {
            Walls.Clear();
            Food.Clear();
            Visited.Clear();

            AgentX = _random.Next(0, Width);
            AgentY = _random.Next(0, Height);
            Visited.Add((AgentX, AgentY));

            for (int i = 0; i < 40; i++) // v15: узкие коридоры, проверка 7x7 зрения на предвидение тупиков
            {
                int x = _random.Next(0, Width);
                int y = _random.Next(0, Height);
                if (x != AgentX || y != AgentY)
                    Walls.Add((x, y));
            }

            for (int i = 0; i < 15; i++) SpawnFood();
            Energy = 120;
            IsDead = false;
            Episode++;
        }

        public void SpawnFood()
        {
            int x, y;
            do { x = _random.Next(0, Width); y = _random.Next(0, Height); }
            while (Walls.Contains((x, y)) || (x == AgentX && y == AgentY));
            Food.Add((x, y));
        }

        public void SpawnFoodAt(int x, int y)
        {
            if (x >= 0 && x < Width && y >= 0 && y < Height &&
                !Walls.Contains((x, y)) && !(x == AgentX && y == AgentY))
                Food.Add((x, y));
        }

        public double PerformAction(int action)
        {
            if (IsDead) return 0;

            int newX = AgentX, newY = AgentY;
            switch (action)
            {
                case 0: newY--; break;
                case 1: newY++; break;
                case 2: newX--; break;
                case 3: newX++; break;
            }

            if (newX < 0 || newX >= Width || newY < 0 || newY >= Height ||
    Walls.Contains((newX, newY)))
                return -0.5; // Было -0.2

            double oldDist = GetDistanceToNearestFood(AgentX, AgentY);
            AgentX = newX;
            AgentY = newY;
            Energy -= 1;

            if (Food.Contains((newX, newY)))
            {
                Food.Remove((newX, newY));
                Score++;
                Energy = Math.Min(100, Energy + 40); // Чуть больше энергии
                SpawnFood();
                return 5.0; // Было 10.0 (снижаем пиковую награду)
            }

            if (Energy <= 0)
            {
                IsDead = true;
                Deaths++;
                return -10.0; // Было -20.0
            }

            // === ГОЛОДНОЕ ЛЮБОПЫТСТВО ===
            double explorationBonus = 0.0;
            if (!Visited.Contains((newX, newY)))
            {
                Visited.Add((newX, newY));
                explorationBonus = 0.1; // Было 0.05
                if (Energy < 50)
                    explorationBonus = 0.2; // Было 0.15 (сильнее мотивируем искать новую еду)
                else if (Energy > 80)
                    explorationBonus = 0.05; // Было 0.02
            }
            double newDist = GetDistanceToNearestFood(AgentX, AgentY);
            double shapingReward = (oldDist - newDist) * 0.3; // Было 0.5
            return -0.05 + shapingReward + explorationBonus; // Было -0.01 (штрафуем за топтание на месте)
        }

        public double GetDistanceToNearestFood(int x, int y)
        {
            if (Food.Count == 0) return 1000;
            double minDist = double.MaxValue;
            foreach (var (fx, fy) in Food)
            {
                double dist = Math.Abs(fx - x) + Math.Abs(fy - y);
                if (dist < minDist) minDist = dist;
            }
            return minDist;
        }

        public void Reset()
        {
            Score = 0;
            Deaths = 0;
            NewEpisode();
        }
    }
}
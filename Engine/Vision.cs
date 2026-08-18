// Engine/Vision.cs
using System;

namespace BrainSim.Engine
{
    public class Vision
    {
        public int Range { get; set; } = 3;  // ← ОБЯЗАТЕЛЬНО 3, не 2!

        public (double[] Sight, int FoodDirection) Scan(World world)
        {
            int diameter = Range * 2 + 1;
            double[] sight = new double[diameter * diameter];
            int idx = 0;

            int closestFoodDist = int.MaxValue;
            int foodDirX = 0, foodDirY = 0;

            for (int dy = -Range; dy <= Range; dy++)
            {
                for (int dx = -Range; dx <= Range; dx++)
                {
                    int x = world.AgentX + dx;
                    int y = world.AgentY + dy;
                    double value = 0.0;

                    if (x < 0 || x >= world.Width || y < 0 || y >= world.Height ||
                        world.Walls.Contains((x, y)))
                    {
                        value = -1.0;
                    }
                    else if (world.Food.Contains((x, y)))
                    {
                        value = 1.0;

                        int dist = Math.Abs(dx) + Math.Abs(dy);
                        if (dist < closestFoodDist)
                        {
                            closestFoodDist = dist;
                            foodDirX = Math.Sign(dx);
                            foodDirY = Math.Sign(dy);
                        }
                    }

                    sight[idx++] = value;
                }
            }

            int foodDirection = 0;
            if (foodDirY < 0) foodDirection = 1;
            else if (foodDirY > 0) foodDirection = 2;
            else if (foodDirX < 0) foodDirection = 3;
            else if (foodDirX > 0) foodDirection = 4;

            return (sight, foodDirection);
        }

        /// <summary>
        /// v11: Полный сенсорный вход (61 нейрон):
        /// [0..48]   зрение 7x7
        /// [49, 50]  чувство позиции
        /// [51, 52]  обоняние-компас
        /// [53..60]  SIN/COS ПАМЯТЬ последних 4 действий
        /// </summary>
        public double[] BuildInput(World world, int[] lastActions)
        {
            var (sight, _) = Scan(world);
            int sightLen = sight.Length; // 49 для Range=3
            var input = new double[sightLen + 12];  // 49 + 12 = 61
            Array.Copy(sight, input, sightLen);

            // Позиция
            input[sightLen] = world.AgentX * 2.0 / (world.Width - 1) - 1.0;
            input[sightLen + 1] = world.AgentY * 2.0 / (world.Height - 1) - 1.0;

            // Компас к еде
            double bestDist = double.MaxValue, bx = 0, by = 0;
            foreach (var (fx, fy) in world.Food)
            {
                double d = Math.Abs(fx - world.AgentX) + Math.Abs(fy - world.AgentY);
                if (d < bestDist)
                {
                    bestDist = d;
                    bx = fx - world.AgentX;
                    by = fy - world.AgentY;
                }
            }
            if (bestDist > 0 && bestDist < double.MaxValue)
            {
                input[sightLen + 2] = bx / bestDist;
                input[sightLen + 3] = by / bestDist;
            }

            // Sin/Cos ПАМЯТЬ (8 нейронов)
            for (int i = 0; i < 4; i++)
            {
                double sin = 0, cos = 0;
                switch (lastActions[i])
                {
                    case 0: sin = 0; cos = -1; break;
                    case 1: sin = 0; cos = 1; break;
                    case 2: sin = -1; cos = 0; break;
                    case 3: sin = 1; cos = 0; break;
                }
                input[sightLen + 4 + i * 2] = sin;
                input[sightLen + 4 + i * 2 + 1] = cos;
            }

            return input;
        }
    }
}
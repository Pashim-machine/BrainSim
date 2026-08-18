// MainWindow.xaml.cs
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using BrainSim.Engine;

namespace BrainSim
{
    public partial class MainWindow : Window
    {
        private readonly World _world;
        private NeuralBrain _brain; // v5: без readonly — чистый сброс без рефлексии
        private readonly Vision _vision;
        private readonly Memory _memory;

        private readonly ObservableCollection<string> _memoryItems = new();

        private readonly int[] _actionHistory = new int[4]; // v10: рабочая память

        private bool _isAlive = false;
        private int _steps = 0;

        private const int CellSize = 25;
        private const int VisionCellSize = 30;

        public MainWindow()
        {
            InitializeComponent();
            _world = new World();
            _brain = new NeuralBrain(bufferSize: 20000); // v14: глубокая память для долгосрочных стратегий
            _vision = new Vision { Range = 3 }; // ← ИСПРАВЛЕНО: было 2, стало 3!
            _memory = new Memory(5);

            LstMemory.ItemsSource = _memoryItems;

            DrawWorld();
            Debug.WriteLine("[Genesis v11] Зрение 7x7 + Adaptive LR + 128 нейронов");
        }

        private async void BtnStart_Click(object sender, RoutedEventArgs e)
        {
            if (_isAlive) return;
            _isAlive = true;
            BtnStart.Content = "Жизнь идет...";
            BtnStart.IsEnabled = false;
            Debug.WriteLine("[Genesis v15] Жизненный цикл запущен"); // Обновлен тег версии
            await LiveCycle();
        }

        private void BtnReset_Click(object sender, RoutedEventArgs e)
        {
            _isAlive = false;
            _world.Reset();
            _memory.Clear();
            _steps = 0;
            _brain = new NeuralBrain(10000);

            Debug.WriteLine("[RESET] Новый мозг создан, буфер опыта очищен"); // Оставили один информативный лог

            TxtScore.Text = "0"; TxtSteps.Text = "0";
            TxtCuriosity.Text = "100%"; TxtExperience.Text = "0";
            TxtEnergy.Text = "100"; TxtDeaths.Text = "0";
            TxtLoss.Text = "0.0000"; TxtSmell.Text = "—";
            EnergyBar.Value = 100;

            _brain.ClearBuffer();

            _memoryItems.Clear();
            for (int i = 0; i < 4; i++) _actionHistory[i] = 0;
            TxtThought.Text = "🧠 Новый мозг создан. Жду опыт...";

            BtnStart.Content = "▶ ЗАПУСТИТЬ ЖИЗНЬ";
            BtnStart.IsEnabled = true;
            DrawWorld();
        }

        private void WorldCanvas_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
        {
            var pos = e.GetPosition(WorldCanvas);
            int x = (int)(pos.X / CellSize);
            int y = (int)(pos.Y / CellSize);
            _world.SpawnFoodAt(x, y);
            Debug.WriteLine($"[GOD] Еда добавлена в ({x},{y})");
            DrawWorld();
        }

        private async Task LiveCycle()
        {
            while (_isAlive)
            {
                // 1. v10: сенсорный вход с ПАМЯТЬЮ
                var (sight, foodDir) = _vision.Scan(_world);
                double[] input = _vision.BuildInput(_world, _actionHistory);

                // v10: PANIC MODE — удваиваем epsilon, если умираем от голода
                double panicBoost = _world.Energy < 25 ? 2.0 : 1.0;
                double savedEps = _brain.ExplorationRate;
                if (panicBoost > 1.0)
                    _brain.ExplorationRate = Math.Min(1.0, _brain.ExplorationRate * panicBoost);

                // 2. Мозг решает
                int action = _brain.GetSmartAction(input, _brain.ExplorationRate);
                _memory.Remember(action);

                // Возвращаем epsilon
                _brain.ExplorationRate = savedEps;

                // v10: Сдвиг истории действий
                _actionHistory[0] = _actionHistory[1];
                _actionHistory[1] = _actionHistory[2];
                _actionHistory[2] = _actionHistory[3];
                _actionHistory[3] = action;

                // 3. Тело действует. v5: БЕЗ IsStuck-штрафа — он учил НЕ идти прямо к еде!
                double reward = _world.PerformAction(action);
                bool done = _world.IsDead;

                // 4. v10: новое состояние с ОБНОВЛЕННОЙ историей
                double[] nextInput = _vision.BuildInput(_world, _actionHistory);

                // 5. Опыт + обучение (v6: 4 апдейта на шаг среды!)
                _brain.Remember(input, action, reward, nextInput, done);
                double loss = _brain.Train(updates: 8, batchSize: 32); // v14: удваиваем скорость переваривания
                _brain.DecayExploration();

                // 6. Смерть → возрождение
                if (done)
                {
                    Debug.WriteLine($"[DEATH] Шаг {_steps}: смерть #{_world.Deaths} → новый мир (эпизод {_world.Episode})");
                    await Task.Delay(300);
                    _world.NewEpisode();
                    _memory.Clear();
                    for (int i = 0; i < 4; i++) _actionHistory[i] = 0; // v10: чистим память
                }

                // 7. Логи
                _steps++;
                if (_steps % 100 == 0)
                {
                    double dist = _world.GetDistanceToNearestFood(_world.AgentX, _world.AgentY);
                    Debug.WriteLine($"[LOG] Step {_steps} | Score: {_world.Score} | Deaths: {_world.Deaths} | " +
                $"Energy: {_world.Energy} | Loss: {loss:F4} | WM: {_brain.WorldModelLoss:F4} | " +
                $"LR: {_brain.LearningRate:F5} | Eps: {_brain.ExplorationRate:F3} | " +
                $"DistFood: {dist:F0} | Batch: {_brain.LastBatchProcessed}/32");
                }

                // 8. UI

                if (done)
                {
                    TxtThought.Text = "💀 Смерть! Рождаюсь в новом мире...";
                    TxtThought.Foreground = Brushes.Red;
                }
                else
                {
                    var thought = GetThought(foodDir, reward);
                    TxtThought.Text = thought.Text;
                    TxtThought.Foreground = thought.Color;
                }
                TxtScore.Text = _world.Score.ToString();
                TxtSteps.Text = _steps.ToString();
                TxtCuriosity.Text = $"{_brain.ExplorationRate * 100:F1}%";
                TxtExperience.Text = _brain.ExperienceCount.ToString();
                TxtEnergy.Text = _world.Energy.ToString();
                TxtDeaths.Text = _world.Deaths.ToString();
                TxtLoss.Text = loss.ToString("F4");
                TxtWorldModelLoss.Text = _brain.WorldModelLoss.ToString("F4");

                double smell = _world.GetDistanceToNearestFood(_world.AgentX, _world.AgentY);
                TxtExplored.Text = _world.Visited.Count.ToString();

                EnergyBar.Value = _world.Energy;
                EnergyBar.Foreground = _world.Energy > 50 ? Brushes.LimeGreen :
                                       _world.Energy > 25 ? Brushes.Orange : Brushes.Red;

                TxtThought.Text = done
                    ? "💀 Смерть! Рождаюсь в новом мире..."
                    : GetThought(foodDir, reward).Text;

                UpdateVision(sight);
                UpdateMemory();
                DrawWorld();

                await Task.Delay(10); // v8: жизнь быстрее в 5 раз
            }
        }

        private (string Text, Brush Color) GetThought(int foodDir, double reward)
        {
            if (reward > 5) return ("😋 ЕДА! Дофамин +10!", Brushes.LimeGreen);
            if (reward < -0.5) return ("💥 Стена! Больно!", Brushes.Red);
            if (reward > 0.3) return ("🧭 Компас ведет к еде!", Brushes.Cyan);
            if (reward > 0.05 && reward < 0.2) return ("🗺 Новая клетка! Исследую...", Brushes.Yellow);
            if (_world.Energy < 30) return ("🥵 ГОЛОД! Рискую ради еды!", Brushes.OrangeRed);
            if (_world.Energy < 50) return ("👃 Надо искать еду...", Brushes.Orange);

            return foodDir switch
            {
                1 => ("👆 Вижу еду сверху!", Brushes.LightGreen),
                2 => ("👇 Вижу еду снизу!", Brushes.LightGreen),
                3 => ("👈 Вижу еду слева!", Brushes.LightGreen),
                4 => ("👉 Вижу еду справа!", Brushes.LightGreen),
                _ => ("🤔 Нейросеть ищет паттерн...", Brushes.LightGray)
            };
        }

        private void UpdateMemory()
        {
            var actions = new List<int>(_memory.RecentActions);
            string[] names = { "↑", "↓", "←", "→" };

            while (_memoryItems.Count > actions.Count)
                _memoryItems.RemoveAt(_memoryItems.Count - 1);

            for (int i = 0; i < actions.Count; i++)
            {
                string text = $"Шаг: {names[actions[i]]}";
                if (i < _memoryItems.Count)
                    _memoryItems[i] = text;
                else
                    _memoryItems.Add(text);
            }
        }

        private void UpdateVision(double[] sight)
        {
            VisionCanvas.Children.Clear();
            int diameter = _vision.Range * 2 + 1;

            for (int y = 0; y < diameter; y++)
            {
                for (int x = 0; x < diameter; x++)
                {
                    double value = sight[y * diameter + x];
                    Brush color;

                    if (x == _vision.Range && y == _vision.Range)
                        color = Brushes.OrangeRed;
                    else if (value > 0.5)
                        color = Brushes.LimeGreen;
                    else if (value < -0.5)
                        color = Brushes.DarkGray;
                    else
                        color = new SolidColorBrush(Color.FromRgb(60, 60, 60));

                    Rectangle rect = new Rectangle
                    {
                        Width = VisionCellSize - 2,
                        Height = VisionCellSize - 2,
                        Fill = color
                    };
                    Canvas.SetLeft(rect, x * VisionCellSize + 1);
                    Canvas.SetTop(rect, y * VisionCellSize + 1);
                    VisionCanvas.Children.Add(rect);
                }
            }
        }

        private void DrawWorld()
        {
            WorldCanvas.Children.Clear();

            for (int x = 0; x < _world.Width; x++)
            {
                for (int y = 0; y < _world.Height; y++)
                {
                    if (_world.Walls.Contains((x, y)))
                        DrawCell(x, y, Brushes.DarkGray);
                    else if (_world.Food.Contains((x, y)))
                        DrawCell(x, y, Brushes.LimeGreen);
                }
            }

            int range = _vision.Range;
            Rectangle visionField = new Rectangle
            {
                Width = (range * 2 + 1) * CellSize,
                Height = (range * 2 + 1) * CellSize,
                Fill = new SolidColorBrush(Color.FromArgb(30, 255, 165, 0)),
                Stroke = Brushes.Orange,
                StrokeThickness = 2
            };
            Canvas.SetLeft(visionField, (_world.AgentX - range) * CellSize);
            Canvas.SetTop(visionField, (_world.AgentY - range) * CellSize);
            WorldCanvas.Children.Add(visionField);

            DrawCell(_world.AgentX, _world.AgentY, Brushes.OrangeRed);
        }

        private void DrawCell(int x, int y, Brush color)
        {
            Rectangle rect = new Rectangle
            {
                Width = CellSize - 2,
                Height = CellSize - 2,
                Fill = color
            };
            Canvas.SetLeft(rect, x * CellSize + 1);
            Canvas.SetTop(rect, y * CellSize + 1);
            WorldCanvas.Children.Add(rect);
        }
    }
}
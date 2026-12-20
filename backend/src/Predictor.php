<?php

declare(strict_types=1);

namespace Diabetes;

/** Evaluates the trained scikit-learn pipelines exported by tools/export_models.py. */
final class Predictor
{
    private const NODE_BYTES = 14;
    private const LEAF = 0xFFFF;

    /** @var array<string, mixed> */
    private readonly array $models;
    private readonly string $forest;

    public function __construct(string $modelDir)
    {
        $this->models = Files::json("$modelDir/classifiers.json");
        $this->forest = Files::read("$modelDir/random_forest.bin");
        if (!str_starts_with($this->forest, 'RF01')) {
            throw new \RuntimeException('random_forest.bin has an unknown format');
        }
    }

    /**
     * @param array<string, float|string> $record all input columns
     * @return float probability of diabetes
     */
    public function probability(string $model, array $record): float
    {
        $x = $this->encode($this->models[$model], $record);
        return $model === 'random_forest' ? $this->forestProbability($x) : $this->logisticProbability($x);
    }

    /**
     * Standardised numerical columns followed by one-hot encoded categories.
     *
     * @param array<string, mixed> $model
     * @param array<string, float|string> $record
     * @return list<float>
     */
    private function encode(array $model, array $record): array
    {
        $x = [];
        foreach ($model['numerical'] as $c) {
            $x[] = ($record[$c['name']] - $c['mean']) / $c['scale'];
        }
        foreach ($model['categorical'] as $c) {
            foreach ($c['values'] as $value) {
                $x[] = $record[$c['name']] === $value ? 1.0 : 0.0;
            }
        }
        return $x;
    }

    /** @param list<float> $x */
    private function logisticProbability(array $x): float
    {
        $z = $this->models['logistic_regression']['intercept'];
        foreach ($this->models['logistic_regression']['coef'] as $i => $w) {
            $z += $w * $x[$i];
        }
        return 1.0 / (1.0 + exp(-$z));
    }

    /** @param list<float> $x */
    private function forestProbability(array $x): float
    {
        // scikit-learn compares 32-bit inputs with 64-bit thresholds.
        $x = array_values(unpack('g*', pack('g*', ...$x)));
        $trees = unpack('V', $this->forest, 4)[1];
        $nodes = 8 + 4 * $trees;
        $sum = 0.0;
        for ($t = 0; $t < $trees; $t++) {
            $i = unpack('V', $this->forest, 8 + 4 * $t)[1];
            while (true) {
                $n = unpack('vfeature/Vright/evalue', $this->forest, $nodes + self::NODE_BYTES * $i);
                if ($n['feature'] === self::LEAF) {
                    $sum += $n['value'];
                    break;
                }
                $i = $x[$n['feature']] <= $n['value'] ? $i + 1 : $n['right'];
            }
        }
        return $sum / $trees;
    }
}

<?php

declare(strict_types=1);

namespace Diabetes\Tests;

use Diabetes\Files;
use Diabetes\Predictor;
use Diabetes\Schema;
use Diabetes\TriageEngine;
use PHPUnit\Framework\TestCase;

/** PHP inference must reproduce the Python models on the records in fixtures/parity.json. */
final class ParityTest extends TestCase
{
    private const MODELS = __DIR__ . '/../models';

    public function testClassifiersMatchScikitLearn(): void
    {
        $predictor = new Predictor(self::MODELS);
        $cases = Files::json(__DIR__ . '/fixtures/parity.json')['predict'];
        self::assertCount(150, $cases);
        foreach ($cases as $case) {
            $record = Schema::completeRecord($case['input']);
            $rf = $predictor->probability('random_forest', $record);
            $lr = $predictor->probability('logistic_regression', $record);
            self::assertEqualsWithDelta($case['random_forest'], $rf, 1e-9);
            self::assertEqualsWithDelta($case['logistic_regression'], $lr, 1e-9);
            self::assertSame($case['class_rf'], (int) ($rf > 0.5));
            self::assertSame($case['class_lr'], (int) ($lr > 0.5));
        }
    }

    public function testTriageMatchesTheResearchCode(): void
    {
        $engine = new TriageEngine(self::MODELS . '/triage_artifact.json');
        $cases = Files::json(__DIR__ . '/fixtures/parity.json')['triage'];
        self::assertCount(200, $cases);
        foreach ($cases as $case) {
            self::assertEqualsWithDelta($case['expected'], $engine->triage($case['input'], $case['alpha']), 1e-9);
        }
    }
}

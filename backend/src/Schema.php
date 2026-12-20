<?php

declare(strict_types=1);

namespace Diabetes;

/** Input columns, defaults and published test metrics of the two baseline classifiers. */
final class Schema
{
    public const DEFAULT_MODEL = 'random_forest';

    public const OPTIONS = [
        'gender' => ['Male', 'Female', 'Other'],
        'ethnicity' => ['Asian', 'White', 'Hispanic', 'Black', 'Other'],
        'education_level' => ['Highschool', 'Graduate', 'Postgraduate', 'No formal'],
        'income_level' => ['Lower-Middle', 'Middle', 'Low', 'Upper-Middle', 'High'],
        'employment_status' => ['Employed', 'Unemployed', 'Retired', 'Student'],
        'smoking_status' => ['Never', 'Former', 'Current'],
        'stress_level' => ['Low', 'Moderate', 'High'],
        'salt_intake_level' => ['Low', 'Moderate', 'High'],
    ];

    public const DEFAULTS = [
        'age' => 50,
        'gender' => 'Male',
        'ethnicity' => 'Asian',
        'education_level' => 'Graduate',
        'income_level' => 'Middle',
        'employment_status' => 'Employed',
        'smoking_status' => 'Never',
        'alcohol_consumption_per_week' => 2,
        'physical_activity_minutes_per_week' => 120,
        'diet_score' => 6.0,
        'sleep_hours_per_day' => 7.0,
        'screen_time_hours_per_day' => 6.0,
        'family_history_diabetes' => 0,
        'hypertension_history' => 0,
        'cardiovascular_history' => 0,
        'bmi' => 25.5,
        'waist_to_hip_ratio' => 0.85,
        'systolic_bp' => 118,
        'diastolic_bp' => 76,
        'heart_rate' => 72,
        'cholesterol_total' => 185,
        'hdl_cholesterol' => 55,
        'ldl_cholesterol' => 100,
        'triglycerides' => 120,
        'glucose_fasting' => 105,
        'glucose_postprandial' => 140,
        'insulin_level' => 8.5,
        'hba1c' => 6.1,
        'diabetes_risk_score' => 28.0,
        'daily_water_intake_liters' => 2.3,
        'stress_level' => 'Moderate',
        'fruit_vegetable_servings_per_day' => 3,
        'annual_health_checkups' => 1,
        'waist_circumference_cm' => 88.0,
        'daily_steps' => 6800,
        'resting_respiratory_rate' => 16,
        'vitamin_d_level_ng_ml' => 28.5,
        'salt_intake_level' => 'Moderate',
        'medication_adherence_score' => 7.5,
    ];

    /** Evaluated on 40,000 test records. */
    public const MODEL_SPECS = [
        'random_forest' => [
            'id' => 'random_forest',
            'name' => 'Random Forest Classifier',
            'badge' => '100 Decision Trees (Ensemble)',
            'type' => 'Non-Linear Ensemble',
            'accuracy' => '91.97%',
            'precision' => '99.83%',
            'recall' => '86.77%',
            'f1_score' => '92.84%',
            'roc_auc' => '0.9426',
            'strength' => 'Exceptional Precision (99.83%) & minimal false alarms (only 36 FP in 40k cases)',
            'tn' => '15,965',
            'fp' => '36',
            'fn' => '3,175',
            'tp' => '20,824',
        ],
        'logistic_regression' => [
            'id' => 'logistic_regression',
            'name' => 'Logistic Regression',
            'badge' => 'Linear Probability Model',
            'type' => 'Linear Baseline',
            'accuracy' => '86.00%',
            'precision' => '87.55%',
            'recall' => '89.38%',
            'f1_score' => '88.43%',
            'roc_auc' => '0.9341',
            'strength' => 'Higher Recall / Sensitivity (89.38%) for broader population screening',
            'tn' => '12,951',
            'fp' => '3,050',
            'fn' => '2,549',
            'tp' => '21,450',
        ],
    ];

    /**
     * Fills absent inputs with the defaults and validates the rest.
     *
     * @param array<string, mixed> $data
     * @return array<string, float|string>
     */
    public static function completeRecord(array $data): array
    {
        $record = [];
        foreach (self::DEFAULTS as $name => $default) {
            $value = array_key_exists($name, $data) ? $data[$name] : $default;
            if (isset(self::OPTIONS[$name])) {
                if (!in_array($value, self::OPTIONS[$name], true)) {
                    throw new InvalidInput("$name must be one of: " . implode(', ', self::OPTIONS[$name]));
                }
                $record[$name] = $value;
            } elseif (is_numeric($value) && is_finite((float) $value)) {
                $record[$name] = (float) $value;
            } else {
                throw new InvalidInput("$name must be a number");
            }
        }
        return $record;
    }
}

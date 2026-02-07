# NutriScan AI - Design Document

## 1. System Overview

### 1.1 Architecture Philosophy

NutriScan AI follows a modern web architecture with AI-first design principles:

- **Client-Side ML**: Custom Linear Regression model implemented in TypeScript for real-time health scoring
- **Explainable AI**: SHAP-inspired feature analysis for transparent recommendations
- **Progressive Enhancement**: Core functionality works offline, enhanced features require connectivity
- **Mobile-First**: Optimized for mobile camera integration and touch interfaces

### 1.2 Technology Stack

**Frontend Framework**: React with TypeScript
- **UI Library**: Tailwind CSS with shadcn/ui components
- **State Management**: React Context API for user profile and app state
- **Image Processing**: HTML5 Canvas API for client-side image optimization
- **ML Framework**: Custom TypeScript implementation for Linear Regression

**Backend Services**:
- **Database**: Supabase (PostgreSQL) for user profiles and food data caching
- **AI Vision**: Google Gemini 2.5 Flash via Lovable AI Gateway
- **Nutrition Data**: Open Food Facts API for comprehensive food database
- **File Storage**: Supabase Storage for user-uploaded images

**Development Tools**:
- **Build Tool**: Vite for fast development and optimized builds
- **Testing**: Vitest for unit tests, Playwright for E2E testing
- **Code Quality**: ESLint, Prettier, TypeScript strict mode

### 1.3 System Architecture Diagram

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   React Client  │    │   Supabase       │    │  External APIs  │
│                 │    │                  │    │                 │
│ ┌─────────────┐ │    │ ┌──────────────┐ │    │ ┌─────────────┐ │
│ │ ML Engine   │ │    │ │ PostgreSQL   │ │    │ │ Gemini 2.5  │ │
│ │ (TypeScript)│ │◄──►│ │ Database     │ │    │ │ Flash       │ │
│ └─────────────┘ │    │ └──────────────┘ │    │ └─────────────┘ │
│                 │    │                  │    │                 │
│ ┌─────────────┐ │    │ ┌──────────────┐ │    │ ┌─────────────┐ │
│ │ XAI Module  │ │    │ │ File Storage │ │    │ │ Open Food   │ │
│ │ (SHAP-like) │ │    │ │              │ │    │ │ Facts API   │ │
│ └─────────────┘ │    │ └──────────────┘ │    │ └─────────────┘ │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 2. Data Models

### 2.1 User Profile Schema

```typescript
interface UserProfile {
  id: string;
  email: string;
  created_at: string;
  updated_at: string;
  
  // Onboarding Data
  diet_preference: 'vegan' | 'vegetarian' | 'non-veg' | null;
  weight: number | null; // kg
  height: number | null; // cm
  age: number | null;
  current_body_type: 'lean' | 'average' | 'muscular' | 'heavy' | null;
  target_body_type: 'lean' | 'average' | 'muscular' | 'heavy' | null;
  allergens: string[]; // Array of allergen IDs
  
  // Computed Fields
  bmi: number | null;
  bmi_category: 'underweight' | 'normal' | 'overweight' | 'obese' | null;
  onboarding_completed: boolean;
  onboarding_step: number; // 0-4
}
```

### 2.2 Food Analysis Schema

```typescript
interface FoodAnalysis {
  id: string;
  user_id: string;
  created_at: string;
  
  // Input Data
  image_url: string;
  scan_mode: 'quick' | 'detailed';
  
  // AI Recognition Results
  food_name: string;
  confidence_score: number; // 0-1
  meal_type: 'breakfast' | 'lunch' | 'dinner' | 'snack';
  food_category: string; // 'fried', 'beverage', 'snack', 'curry', etc.
  
  // Nutritional Data (per 100g)
  nutrition: NutritionalInfo;
  
  // ML Health Scoring
  health_score: number; // 0-100
  feature_contributions: FeatureContribution[];
  
  // Allergen Detection
  detected_allergens: string[];
  allergen_warnings: AllergenWarning[];
  
  // Alternatives
  alternatives: FoodAlternative[];
}

interface NutritionalInfo {
  calories: number;
  protein: number;
  carbohydrates: number;
  fat: number;
  saturated_fat: number;
  sugar: number;
  fiber: number;
  sodium: number;
  processing_level: number; // 1-4 (NOVA classification)
}

interface FeatureContribution {
  feature: string;
  value: number;
  contribution: number; // Positive/negative impact on health score
  explanation: string;
}

interface AllergenWarning {
  allergen: string;
  confidence: 'high' | 'medium' | 'low';
  source: 'keyword' | 'composition' | 'both';
  message: string;
}

interface FoodAlternative {
  name: string;
  nutrition: NutritionalInfo;
  health_score: number;
  improvement_score: number; // Difference from original
  explanation: string;
  is_best_choice: boolean;
  allergen_safe: boolean;
}
```

### 2.3 ML Model Schema

```typescript
interface MLModel {
  id: string;
  version: string;
  created_at: string;
  
  // Model Parameters
  weights: number[]; // Feature weights
  bias: number;
  feature_names: string[];
  normalization_params: {
    means: number[];
    std_devs: number[];
  };
  
  // Training Metadata
  training_accuracy: number;
  validation_accuracy: number;
  epochs_trained: number;
  learning_rate: number;
  training_data_size: number;
}
```

## 3. Core Components Design

### 3.1 Machine Learning Engine

**Design Decision**: Implement custom Linear Regression in TypeScript rather than using external ML libraries to maintain full control over the model and ensure fast client-side inference.

```typescript
class HealthScorePredictor {
  private weights: number[];
  private bias: number;
  private normalizationParams: NormalizationParams;
  
  constructor(model: MLModel) {
    this.weights = model.weights;
    this.bias = model.bias;
    this.normalizationParams = model.normalization_params;
  }
  
  predict(nutrition: NutritionalInfo): number {
    const features = this.extractFeatures(nutrition);
    const normalizedFeatures = this.normalize(features);
    
    const score = normalizedFeatures.reduce((sum, feature, index) => 
      sum + feature * this.weights[index], this.bias
    );
    
    return Math.max(0, Math.min(100, score)); // Clamp to 0-100
  }
  
  private extractFeatures(nutrition: NutritionalInfo): number[] {
    return [
      nutrition.calories,
      nutrition.protein,
      nutrition.carbohydrates,
      nutrition.fat,
      nutrition.saturated_fat,
      nutrition.sugar,
      nutrition.fiber,
      nutrition.sodium,
      nutrition.processing_level
    ];
  }
}
```

**Rationale**: Client-side ML ensures instant predictions without API calls, improving user experience and reducing server costs.

### 3.2 Explainable AI Module

**Design Decision**: Implement SHAP-inspired feature contribution analysis to provide transparent explanations for health scores and recommendations.

```typescript
class ExplainableAI {
  private baselineNutrition: NutritionalInfo;
  private predictor: HealthScorePredictor;
  
  constructor(predictor: HealthScorePredictor) {
    this.predictor = predictor;
    this.baselineNutrition = this.getBaselineNutrition();
  }
  
  explainPrediction(nutrition: NutritionalInfo): FeatureContribution[] {
    const baselineScore = this.predictor.predict(this.baselineNutrition);
    const actualScore = this.predictor.predict(nutrition);
    
    return this.calculateFeatureContributions(
      nutrition, 
      this.baselineNutrition, 
      actualScore - baselineScore
    );
  }
  
  compareAlternatives(original: NutritionalInfo, alternative: NutritionalInfo): ComparisonResult {
    const originalContributions = this.explainPrediction(original);
    const alternativeContributions = this.explainPrediction(alternative);
    
    return this.generateComparison(originalContributions, alternativeContributions);
  }
}
```

**Rationale**: Explainable AI builds user trust and provides educational value, helping users understand nutrition principles.

### 3.3 Food Recognition Service

**Design Decision**: Use Google Gemini 2.5 Flash for food recognition with structured prompts optimized for nutritional analysis.

```typescript
class FoodRecognitionService {
  private aiGateway: LovableAIGateway;
  
  async analyzeFood(imageFile: File, scanMode: ScanMode): Promise<FoodAnalysis> {
    const optimizedImage = await this.optimizeImage(imageFile);
    const prompt = this.buildPrompt(scanMode);
    
    const response = await this.aiGateway.analyzeImage(optimizedImage, prompt);
    const parsedResult = this.parseAIResponse(response);
    
    return {
      ...parsedResult,
      scan_mode: scanMode,
      confidence_score: this.calculateConfidence(parsedResult),
      nutrition: await this.enrichNutritionalData(parsedResult.food_name)
    };
  }
  
  private buildPrompt(scanMode: ScanMode): string {
    const basePrompt = `Analyze this food image and provide:
      1. Food name (be specific, e.g., "Butter Chicken" not just "curry")
      2. Meal type (breakfast/lunch/dinner/snack)
      3. Food category (fried/beverage/snack/curry/etc.)
      4. Estimated nutritional values per 100g
      5. Processing level (1=unprocessed, 4=ultra-processed)`;
    
    if (scanMode === 'detailed') {
      return basePrompt + `
      6. Cooking method details
      7. Visible ingredients
      8. Portion size estimation`;
    }
    
    return basePrompt;
  }
}
```

**Rationale**: Structured prompts ensure consistent AI responses, while scan modes provide appropriate detail levels for different use cases.

### 3.4 Alternative Generation Engine

**Design Decision**: Combine category-based search with health score filtering to generate contextually relevant and healthier alternatives.

```typescript
class AlternativeGenerator {
  private openFoodFacts: OpenFoodFactsAPI;
  private predictor: HealthScorePredictor;
  private allergenDetector: AllergenDetector;
  
  async generateAlternatives(
    originalFood: FoodAnalysis, 
    userProfile: UserProfile
  ): Promise<FoodAlternative[]> {
    
    const searchTerms = this.generateSearchTerms(originalFood);
    const candidates = await this.searchAlternatives(searchTerms);
    
    const filteredCandidates = this.filterByDietPreference(
      candidates, 
      userProfile.diet_preference
    );
    
    const scoredAlternatives = await this.scoreAlternatives(
      filteredCandidates, 
      originalFood.health_score
    );
    
    const allergenSafeAlternatives = this.filterAllergens(
      scoredAlternatives, 
      userProfile.allergens
    );
    
    return this.rankAndSelectTop(allergenSafeAlternatives, 5);
  }
  
  private generateSearchTerms(food: FoodAnalysis): string[] {
    const categoryMappings = {
      'curry': ['dal', 'sabzi', 'tandoori', 'grilled'],
      'fried': ['baked', 'grilled', 'steamed', 'air-fried'],
      'beverage': ['fresh juice', 'coconut water', 'herbal tea'],
      'snack': ['nuts', 'fruits', 'yogurt', 'whole grain']
    };
    
    return categoryMappings[food.food_category] || ['healthy', 'nutritious'];
  }
}
```

**Rationale**: Category-aware search ensures alternatives are contextually appropriate, while multi-layer filtering respects user preferences and safety requirements.

## 4. User Interface Design

### 4.1 Progressive Onboarding Flow

**Design Decision**: Implement a 4-step wizard with progress indication and skip options to balance data collection with user experience.

```typescript
interface OnboardingStep {
  id: number;
  title: string;
  description: string;
  component: React.ComponentType<OnboardingStepProps>;
  required: boolean;
  validation: (data: any) => ValidationResult;
}

const onboardingSteps: OnboardingStep[] = [
  {
    id: 1,
    title: "Diet Preferences",
    description: "Help us understand your dietary choices",
    component: DietPreferenceStep,
    required: false,
    validation: validateDietPreference
  },
  {
    id: 2,
    title: "Body Metrics",
    description: "Share your basic measurements",
    component: BodyMetricsStep,
    required: true,
    validation: validateBodyMetrics
  },
  {
    id: 3,
    title: "Body Goals",
    description: "What's your target body composition?",
    component: BodyGoalsStep,
    required: false,
    validation: validateBodyGoals
  },
  {
    id: 4,
    title: "Allergies & Restrictions",
    description: "Keep yourself safe from allergens",
    component: AllergenStep,
    required: false,
    validation: validateAllergens
  }
];
```

**Rationale**: Progressive disclosure reduces cognitive load while ensuring essential data (BMI calculation) is collected.

### 4.2 Dual Scan Mode Interface

**Design Decision**: Provide distinct UI flows for Quick Scan (packaged foods) and Detailed Log (homemade meals) to optimize user experience for different scenarios.

```typescript
interface ScanModeConfig {
  mode: 'quick' | 'detailed';
  title: string;
  description: string;
  icon: React.ComponentType;
  cameraSettings: CameraSettings;
  analysisDepth: 'basic' | 'comprehensive';
}

const scanModes: ScanModeConfig[] = [
  {
    mode: 'quick',
    title: "Quick Scan",
    description: "Perfect for packaged foods and snacks",
    icon: ZapIcon,
    cameraSettings: { focusMode: 'macro', flashMode: 'auto' },
    analysisDepth: 'basic'
  },
  {
    mode: 'detailed',
    title: "Detailed Log",
    description: "Comprehensive analysis for homemade meals",
    icon: SearchIcon,
    cameraSettings: { focusMode: 'continuous', flashMode: 'off' },
    analysisDepth: 'comprehensive'
  }
];
```

**Rationale**: Mode-specific optimization improves accuracy and user satisfaction by tailoring the experience to food type.

### 4.3 Comparative Analysis Display

**Design Decision**: Use side-by-side comparison cards with color-coded improvements and expandable details for easy decision-making.

```typescript
interface ComparisonCardProps {
  original: FoodAnalysis;
  alternative: FoodAlternative;
  showDetails: boolean;
  onToggleDetails: () => void;
}

const ComparisonCard: React.FC<ComparisonCardProps> = ({
  original,
  alternative,
  showDetails,
  onToggleDetails
}) => {
  const improvements = calculateImprovements(original.nutrition, alternative.nutrition);
  
  return (
    <Card className="relative">
      {alternative.is_best_choice && <BestChoiceBadge />}
      
      <CardHeader>
        <div className="flex justify-between items-center">
          <h3 className="font-semibold">{alternative.name}</h3>
          <HealthScoreBadge score={alternative.health_score} />
        </div>
      </CardHeader>
      
      <CardContent>
        <NutritionComparison 
          improvements={improvements}
          showDetails={showDetails}
        />
        
        <ExplanationSection explanation={alternative.explanation} />
        
        {alternative.allergen_safe === false && (
          <AllergenWarning allergens={original.detected_allergens} />
        )}
      </CardContent>
      
      <CardFooter>
        <Button onClick={onToggleDetails} variant="outline">
          {showDetails ? 'Less Details' : 'More Details'}
        </Button>
      </CardFooter>
    </Card>
  );
};
```

**Rationale**: Visual hierarchy and progressive disclosure help users quickly identify the best options while providing detailed information on demand.

## 5. Security & Privacy Design

### 5.1 Data Protection Strategy

**Design Decision**: Implement privacy-by-design principles with minimal data collection and user control over data retention.

- **Image Processing**: Images processed client-side when possible, server-side images deleted after analysis
- **User Data**: Encrypted at rest using Supabase's built-in encryption
- **API Keys**: Stored securely in environment variables, never exposed to client
- **Data Retention**: User can delete analysis history, profile data retained only while account is active

### 5.2 Security Measures

```typescript
interface SecurityConfig {
  imageUpload: {
    maxFileSize: number; // 10MB
    allowedTypes: string[]; // ['image/jpeg', 'image/png', 'image/webp']
    virusScanning: boolean;
  };
  apiSecurity: {
    rateLimiting: {
      requests: number; // 100 per hour per user
      window: number; // 3600 seconds
    };
    authentication: 'supabase-jwt';
    cors: {
      origins: string[];
      credentials: boolean;
    };
  };
  dataValidation: {
    inputSanitization: boolean;
    sqlInjectionPrevention: boolean;
    xssProtection: boolean;
  };
}
```

**Rationale**: Multi-layered security approach protects against common web vulnerabilities while maintaining performance.

## 6. Performance Optimization

### 6.1 Client-Side Optimization

**Design Decision**: Implement aggressive caching and lazy loading to minimize load times and API calls.

```typescript
class PerformanceOptimizer {
  private imageCache = new Map<string, string>();
  private nutritionCache = new Map<string, NutritionalInfo>();
  private modelCache: MLModel | null = null;
  
  async optimizeImage(file: File): Promise<string> {
    const cacheKey = await this.generateImageHash(file);
    
    if (this.imageCache.has(cacheKey)) {
      return this.imageCache.get(cacheKey)!;
    }
    
    const optimized = await this.compressImage(file, {
      maxWidth: 1024,
      maxHeight: 1024,
      quality: 0.8,
      format: 'webp'
    });
    
    this.imageCache.set(cacheKey, optimized);
    return optimized;
  }
  
  async loadMLModel(): Promise<MLModel> {
    if (this.modelCache) {
      return this.modelCache;
    }
    
    const model = await this.fetchLatestModel();
    this.modelCache = model;
    
    // Preload model in service worker for offline access
    await this.cacheModelForOffline(model);
    
    return model;
  }
}
```

**Rationale**: Client-side optimization reduces server load and improves user experience, especially on mobile devices with limited bandwidth.

### 6.2 API Optimization Strategy

- **Request Batching**: Combine multiple nutrition lookups into single API calls
- **Response Caching**: Cache Open Food Facts responses for 24 hours
- **Lazy Loading**: Load alternatives only when user requests them
- **Progressive Enhancement**: Core features work offline, enhanced features require connectivity

## 7. Testing Strategy

### 7.1 Unit Testing Approach

```typescript
// ML Model Testing
describe('HealthScorePredictor', () => {
  test('should predict health scores within expected range', () => {
    const predictor = new HealthScorePredictor(mockModel);
    const healthyFood = createMockNutrition({ fiber: 10, protein: 20, sugar: 2 });
    const unhealthyFood = createMockNutrition({ sugar: 50, saturated_fat: 20, sodium: 2000 });
    
    expect(predictor.predict(healthyFood)).toBeGreaterThan(70);
    expect(predictor.predict(unhealthyFood)).toBeLessThan(30);
  });
});

// XAI Testing
describe('ExplainableAI', () => {
  test('should provide meaningful feature contributions', () => {
    const xai = new ExplainableAI(mockPredictor);
    const contributions = xai.explainPrediction(mockNutrition);
    
    expect(contributions).toHaveLength(9); // 9 features
    expect(contributions.every(c => c.explanation.length > 0)).toBe(true);
  });
});
```

### 7.2 Integration Testing

- **AI Gateway Testing**: Mock Gemini API responses for consistent testing
- **Database Testing**: Test Supabase integration with test database
- **API Testing**: Test Open Food Facts integration with rate limiting
- **E2E Testing**: Full user journey testing with Playwright

### 7.3 Performance Testing

- **Load Testing**: Simulate concurrent users analyzing foods
- **Memory Testing**: Monitor client-side memory usage during ML inference
- **Network Testing**: Test app behavior under poor network conditions
- **Mobile Testing**: Performance testing on various mobile devices

## 8. Deployment & Infrastructure

### 8.1 Deployment Strategy

**Design Decision**: Use Vercel for frontend deployment with Supabase for backend services to ensure global CDN distribution and automatic scaling.

```yaml
# vercel.json
{
  "framework": "vite",
  "buildCommand": "npm run build",
  "outputDirectory": "dist",
  "functions": {
    "app/api/**/*.ts": {
      "runtime": "nodejs18.x"
    }
  },
  "env": {
    "VITE_SUPABASE_URL": "@supabase-url",
    "VITE_SUPABASE_ANON_KEY": "@supabase-anon-key",
    "VITE_AI_GATEWAY_URL": "@ai-gateway-url"
  }
}
```

### 8.2 Environment Configuration

```typescript
interface EnvironmentConfig {
  development: {
    aiGateway: 'http://localhost:3001';
    supabase: 'local-supabase-instance';
    logLevel: 'debug';
    mockAI: true;
  };
  staging: {
    aiGateway: 'https://staging-ai.lovable.dev';
    supabase: 'staging-supabase-url';
    logLevel: 'info';
    mockAI: false;
  };
  production: {
    aiGateway: 'https://ai.lovable.dev';
    supabase: 'production-supabase-url';
    logLevel: 'error';
    mockAI: false;
  };
}
```

**Rationale**: Environment-specific configuration ensures proper testing and monitoring across deployment stages.

## 9. Monitoring & Analytics

### 9.1 Performance Monitoring

```typescript
interface PerformanceMetrics {
  imageAnalysisTime: number;
  healthScoreCalculationTime: number;
  alternativeGenerationTime: number;
  totalResponseTime: number;
  errorRate: number;
  userSatisfactionScore: number;
}

class AnalyticsService {
  trackFoodAnalysis(metrics: PerformanceMetrics) {
    // Track analysis performance
    this.recordMetric('food_analysis_duration', metrics.totalResponseTime);
    this.recordMetric('ml_inference_time', metrics.healthScoreCalculationTime);
    
    // Track accuracy metrics
    if (metrics.userSatisfactionScore) {
      this.recordMetric('user_satisfaction', metrics.userSatisfactionScore);
    }
  }
  
  trackUserJourney(event: UserJourneyEvent) {
    // Track onboarding completion
    // Track feature adoption
    // Track user retention
  }
}
```

### 9.2 Error Monitoring

- **Client-Side Errors**: Sentry integration for JavaScript errors
- **API Errors**: Structured logging for API failures
- **ML Model Errors**: Monitoring for prediction failures and accuracy drift
- **User Feedback**: In-app feedback system for incorrect predictions

## 10. Accessibility & Internationalization

### 10.1 Accessibility Design

**Design Decision**: Implement WCAG 2.1 AA compliance from the ground up rather than retrofitting accessibility features.

```typescript
interface AccessibilityFeatures {
  screenReader: {
    altText: 'Comprehensive alt text for all images';
    ariaLabels: 'Descriptive labels for interactive elements';
    landmarks: 'Proper heading hierarchy and navigation landmarks';
  };
  keyboard: {
    navigation: 'Full keyboard navigation support';
    focusManagement: 'Logical focus order and visible focus indicators';
    shortcuts: 'Keyboard shortcuts for common actions';
  };
  visual: {
    contrast: 'Minimum 4.5:1 contrast ratio';
    textScaling: 'Support for 200% text scaling';
    colorBlindness: 'Color-blind friendly design patterns';
  };
  motor: {
    touchTargets: 'Minimum 44px touch targets';
    gestureAlternatives: 'Alternative input methods for gestures';
  };
}
```

### 10.2 Internationalization Strategy

- **Initial Launch**: English (US) and Hindi (India)
- **Text Externalization**: All user-facing text in translation files
- **Cultural Adaptation**: Region-specific food databases and dietary preferences
- **RTL Support**: Prepared for Arabic and Hebrew language support

## 11. Success Metrics & KPIs

### 11.1 Technical Metrics

- **Food Recognition Accuracy**: >85% correct identification
- **Health Score Correlation**: >0.8 correlation with nutritionist ratings
- **Response Time**: <5 seconds for complete analysis
- **Uptime**: 99.9% availability
- **Error Rate**: <1% of requests result in errors

### 11.2 User Experience Metrics

- **Onboarding Completion**: >70% of users complete onboarding
- **Daily Active Users**: Track engagement and retention
- **Feature Adoption**: Monitor usage of different scan modes and alternatives
- **User Satisfaction**: >4.5/5 average rating in app stores

### 11.3 Business Metrics

- **Time to Value**: <2 minutes from signup to first successful scan
- **User Retention**: >60% 7-day retention, >30% 30-day retention
- **Health Impact**: User-reported dietary improvements
- **Accuracy Feedback**: >90% of users find alternatives helpful

## 12. Future Enhancements

### 12.1 Planned Features (Phase 2)

- **Meal Planning**: AI-powered weekly meal planning based on user preferences
- **Recipe Integration**: Suggest recipes using healthier alternatives
- **Social Features**: Share healthy food discoveries with friends
- **Wearable Integration**: Sync with fitness trackers for comprehensive health tracking

### 12.2 Advanced AI Features (Phase 3)

- **Personalized ML Models**: User-specific health scoring based on individual responses
- **Temporal Analysis**: Track dietary improvements over time
- **Predictive Recommendations**: Suggest foods based on time of day, weather, and activity
- **Voice Interface**: Voice-based food logging and queries

### 12.3 Enterprise Features (Phase 4)

- **Nutritionist Dashboard**: Professional tools for dietary counseling
- **Corporate Wellness**: Integration with workplace wellness programs
- **Healthcare Integration**: Connect with electronic health records
- **Research Platform**: Anonymized data for nutrition research

This design document provides a comprehensive foundation for building NutriScan AI while maintaining flexibility for future enhancements and scalability requirements.
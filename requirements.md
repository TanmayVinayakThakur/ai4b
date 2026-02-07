# NutriScan AI - Requirements Specification

## Project Overview

NutriScan AI is a web-based intelligent nutrition analysis platform that leverages Computer Vision, Machine Learning, and Explainable AI (XAI) to identify food items from images and provide personalized healthier alternatives.

## Problem Statement

Modern dietary choices significantly impact health outcomes, yet consumers often lack the knowledge to make informed food decisions. Existing nutrition apps typically provide raw data without actionable insights or explanations.

## Solution Goals

- **Automatic Food Recognition** - Eliminate manual food logging through AI vision
- **Health Score Calculation** - Use ML to quantify food healthiness objectively  
- **Explainable Recommendations** - Provide transparent reasoning for why alternatives are healthier
- **Personalization** - Consider individual diet preferences, allergies, and body goals

## User Stories

### Epic 1: User Onboarding & Profile Management

#### US1.1: Progressive Onboarding Flow
**As a** new user  
**I want** to complete a guided 4-step onboarding process  
**So that** the app can provide personalized nutrition recommendations

**Acceptance Criteria:**
- [ ] Step 1: Diet preference selection (vegan, vegetarian, non-veg)
- [ ] Step 2: Body metrics input (weight, height, age)
- [ ] Step 3: Body composition goals (current vs target body type: lean, average, muscular, heavy)
- [ ] Step 4: Allergen selection from comprehensive list
- [ ] Progress indicator showing completion status
- [ ] Ability to skip and complete later
- [ ] Data validation for all inputs

#### US1.2: BMI Calculation & Visualization
**As a** user  
**I want** to see my BMI calculated and categorized  
**So that** I understand my current health status

**Acceptance Criteria:**
- [ ] Real-time BMI calculation: weight / (height in meters)²
- [ ] BMI categorization: Underweight (<18.5), Normal (18.5-25), Overweight (25-30), Obese (>30)
- [ ] Color-coded visual scale with appropriate colors
- [ ] BMI value display with category label

#### US1.3: Profile Management
**As a** user  
**I want** to update my profile information  
**So that** recommendations stay relevant to my changing needs

**Acceptance Criteria:**
- [ ] Edit diet preferences
- [ ] Update body metrics and goals
- [ ] Modify allergen list
- [ ] Profile completion status tracking
- [ ] Data persistence across sessions

### Epic 2: AI-Powered Food Recognition

#### US2.1: Image-Based Food Identification
**As a** user  
**I want** to upload a food image and get automatic identification  
**So that** I don't have to manually search for food items

**Acceptance Criteria:**
- [ ] Support image upload from camera or gallery
- [ ] Integration with Google Gemini 2.5 Flash via Lovable AI Gateway
- [ ] Food name identification with confidence score (0-1)
- [ ] Nutritional value estimation per 100g
- [ ] Meal type detection (breakfast, lunch, dinner, snack)
- [ ] Food category classification (fried, beverage, snack, curry, etc.)
- [ ] Error handling for unclear or non-food images

#### US2.2: Dual Scan Modes
**As a** user  
**I want** different scanning modes for different food types  
**So that** I get appropriate analysis for packaged vs homemade foods

**Acceptance Criteria:**
- [ ] Quick Scan mode for packaged foods with barcodes
- [ ] Detailed Log mode for homemade meals
- [ ] Mode selection interface
- [ ] Different AI prompts and processing for each mode
- [ ] Appropriate UI feedback for each mode

### Epic 3: Machine Learning Health Scoring

#### US3.1: Health Score Calculation
**As a** user  
**I want** to see an objective health score for identified foods  
**So that** I can quickly understand how healthy a food item is

**Acceptance Criteria:**
- [ ] Custom Linear Regression model implementation in TypeScript
- [ ] 9 nutritional features: Calories, Protein, Carbs, Fat, Saturated Fat, Sugar, Fiber, Sodium, Processing Level
- [ ] Feature normalization and weighting
- [ ] Score output as 0-100 scale
- [ ] Model training using Open Food Facts data
- [ ] Real-time prediction capability

#### US3.2: Dynamic Model Training
**As a** system  
**I want** to train the ML model with fresh data  
**So that** health scores remain accurate and up-to-date

**Acceptance Criteria:**
- [ ] Fetch training data from Open Food Facts API
- [ ] 8 food categories: vegetables, legumes, whole-grains, fruits, nuts, dairy, snacks, beverages
- [ ] Gradient descent implementation with configurable epochs and learning rate
- [ ] Model persistence and loading
- [ ] Training data validation and preprocessing

### Epic 4: Explainable AI Recommendations

#### US4.1: Feature Importance Analysis
**As a** user  
**I want** to understand why an alternative food is healthier  
**So that** I can make informed dietary decisions

**Acceptance Criteria:**
- [ ] SHAP-inspired feature contribution analysis
- [ ] Comparison between baseline and alternative foods
- [ ] Feature-by-feature breakdown showing improvements/deteriorations
- [ ] Human-readable explanations for each nutritional metric
- [ ] Visual indicators for better/worse changes

#### US4.2: Transparent Health Insights
**As a** user  
**I want** actionable explanations for each nutritional metric  
**So that** I understand the health impact of my food choices

**Acceptance Criteria:**
- [ ] Calories: Weight management and energy intake explanations
- [ ] Protein: Muscle building and satiety benefits
- [ ] Sugar: Energy crashes and diabetes risk information
- [ ] Fiber: Digestive health and gut health benefits
- [ ] Saturated Fat: Heart disease and cholesterol impact
- [ ] Sodium: Blood pressure and water retention effects
- [ ] Clear, jargon-free language for all explanations

### Epic 5: Personalized Alternative Generation

#### US5.1: Smart Alternative Suggestions
**As a** user  
**I want** to receive personalized healthier food alternatives  
**So that** I can make better dietary choices aligned with my preferences

**Acceptance Criteria:**
- [ ] Category-aware search term generation
- [ ] Integration with Open Food Facts for alternative discovery
- [ ] Filtering based on user diet preferences (vegan/vegetarian/non-veg)
- [ ] Regional focus on Indian food categories
- [ ] Deduplication algorithm to prevent repeated suggestions
- [ ] Ranking alternatives by health score improvement

#### US5.2: Contextual Recommendations
**As a** user  
**I want** alternatives that match the context of my original food choice  
**So that** suggestions are practical and appealing

**Acceptance Criteria:**
- [ ] Indian curry → healthier Indian options (tandoori vs butter chicken)
- [ ] Fried snacks → baked/air-fried versions
- [ ] Sugary desserts → healthier sweet alternatives
- [ ] Meal type consistency (breakfast alternatives for breakfast foods)
- [ ] Cultural and regional food preferences consideration

### Epic 6: Comprehensive Allergen Detection

#### US6.1: Multi-Layer Allergen Detection
**As a** user with food allergies  
**I want** to be warned about potential allergens in foods  
**So that** I can avoid harmful ingredients

**Acceptance Criteria:**
- [ ] Keyword-based detection for 15+ allergen categories
- [ ] Food composition mapping for common dishes
- [ ] Dual-layer detection: keywords + composition database
- [ ] Prominent allergen warning cards
- [ ] Comprehensive allergen database: dairy, nuts, gluten, shellfish, eggs, soy, etc.
- [ ] Regional allergen considerations (paneer, ghee for dairy)

#### US6.2: Allergen-Safe Alternatives
**As a** user with allergies  
**I want** alternative suggestions that are safe for my allergies  
**So that** I can find suitable food options

**Acceptance Criteria:**
- [ ] Filter alternatives based on user's allergen profile
- [ ] Clear indication of allergen-free status
- [ ] Alternative ranking considering allergen safety
- [ ] Warning if no safe alternatives are found

### Epic 7: User Interface & Experience

#### US7.1: Responsive Design
**As a** user on any device  
**I want** a consistent and usable interface  
**So that** I can access the app from mobile, tablet, or desktop

**Acceptance Criteria:**
- [ ] Mobile-first responsive design
- [ ] Touch-friendly interface elements
- [ ] Optimized image upload for mobile cameras
- [ ] Fast loading times and smooth animations
- [ ] Accessibility compliance (WCAG guidelines)

#### US7.2: Comparative Analysis Display
**As a** user  
**I want** to see clear comparisons between foods  
**So that** I can easily understand the differences

**Acceptance Criteria:**
- [ ] Side-by-side nutritional comparison tables
- [ ] Color-coded improvements (green for better, red for worse)
- [ ] Best Choice Badge for AI-selected optimal alternative
- [ ] Visual progress bars for nutritional metrics
- [ ] Expandable detailed view for full nutritional breakdown

### Epic 8: Data Integration & Performance

#### US8.1: Real-Time Nutrition Data
**As a** user  
**I want** access to current and comprehensive nutrition information  
**So that** I get accurate and up-to-date food data

**Acceptance Criteria:**
- [ ] Integration with Open Food Facts API
- [ ] Real-time data fetching and caching
- [ ] Fallback mechanisms for API failures
- [ ] Data validation and error handling
- [ ] Support for regional food databases

#### US8.2: Performance Optimization
**As a** user  
**I want** fast response times for all operations  
**So that** the app feels responsive and efficient

**Acceptance Criteria:**
- [ ] Image processing optimization
- [ ] ML model inference under 2 seconds
- [ ] API response caching
- [ ] Progressive loading for large datasets
- [ ] Offline capability for core features

## Non-Functional Requirements

### Performance
- Image analysis response time: < 5 seconds
- Health score calculation: < 2 seconds
- Alternative generation: < 3 seconds
- App load time: < 3 seconds

### Security
- Secure image upload and processing
- User data encryption at rest and in transit
- API key protection
- Privacy-compliant data handling

### Scalability
- Support for concurrent users
- Efficient API usage and rate limiting
- Scalable cloud infrastructure (Supabase)
- Optimized database queries

### Usability
- Intuitive user interface
- Minimal learning curve
- Clear error messages and guidance
- Accessibility compliance

## Success Metrics

### User Engagement
- Daily active users
- Session duration
- Feature adoption rates
- User retention rates

### Accuracy Metrics
- Food identification accuracy (>85%)
- Health score correlation with nutritionist ratings
- User satisfaction with alternatives
- Allergen detection accuracy (>95%)

### Business Metrics
- User onboarding completion rate (>70%)
- Time to first successful scan (<2 minutes)
- User-reported health improvements
- App store ratings and reviews

## Technical Constraints

- Must work on modern web browsers (Chrome, Safari, Firefox, Edge)
- Mobile-responsive design required
- Integration with existing Supabase infrastructure
- Compliance with food data regulations
- API rate limits and usage optimization

## Future Enhancements

- Meal planning and tracking
- Integration with fitness trackers
- Social features and community
- Nutritionist consultation booking
- Recipe suggestions based on available ingredients
- Barcode scanning for packaged foods
- Voice-based food logging
- Integration with grocery delivery servicesAn 
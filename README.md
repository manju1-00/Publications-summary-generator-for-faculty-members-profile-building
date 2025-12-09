# Publication Summary Platform

Publication Summary Platform is a comprehensive academic tool designed to help faculty members and researchers manage, analyze, and summarize their publications. The platform provides powerful features for importing, organizing, and exporting publication data, making it easier to track and showcase research output.

## Key Features

- **Publication Import**: Easily import publications from various sources including BibTeX format
- **Interactive Dashboard**: View and manage all your publications in one centralized location
- **Advanced Search & Filter**: Quickly find specific publications using powerful search and filtering options
- **Export Capabilities**: Export your publication data in multiple formats including Excel for further analysis
- **Publication Analytics**: Gain insights into your research output with visual statistics and metrics
- **Responsive Design**: Access your publication data from any device with a clean, modern interface

## Technology Stack

- **Framework**: Next.js (with App Router)
- **Styling**: Tailwind CSS
- **UI Components**: Radix UI & ShadCN UI
- **Database**: Supabase
- **Data Processing**: Citation.js
- **Language**: TypeScript

## Getting Started

Follow these instructions to set up and run the project locally.

### Prerequisites

- Node.js (version 18 or later)
- npm or yarn
- Supabase account (for database services)

### 1. Set Up Environment Variables

Create a new file named `.env.local` in the root of the project directory and add the following environment variables:

```
NEXT_PUBLIC_SUPABASE_URL=your_supabase_url
NEXT_PUBLIC_SUPABASE_ANON_KEY=your_supabase_anon_key
```

### 2. Install Dependencies

Open your terminal and run the following command to install the required packages:

```bash
npm install
# or
yarn install
```

### 3. Run the Development Server

Once the dependencies are installed, start the Next.js development server:

```bash
npm run dev
# or
yarn dev
```

The application will be available at [http://localhost:3000](http://localhost:3000).

## Usage

1. **Import Publications**: Navigate to the import section and upload your BibTeX file or add publications manually.
2. **View Dashboard**: See all your publications in a clean, organized layout.
3. **Search & Filter**: Use the search bar and filters to find specific publications.
4. **Export Data**: Export your publication data in Excel format for further analysis or reporting.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
